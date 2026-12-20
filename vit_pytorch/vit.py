import torch
from torch import nn
from torch.nn import Module, ModuleList

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

# helpers

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)

def _positive_pair(name, value):
    h, w = pair(value)
    if not (_is_int(h) and _is_int(w)) or h <= 0 or w <= 0:
        raise ValueError(f'{name} must be a positive integer or a pair of positive integers, got {value!r}')
    return h, w

def _check_positive_int(name, value):
    if not _is_int(value) or value <= 0:
        raise ValueError(f'{name} must be a positive integer, got {value!r}')

def validate_image_input(img, *, channels, image_height, image_width):
    """Raise a clear ValueError when an input tensor cannot be patchified by this model."""
    if img.ndim != 4:
        raise ValueError(
            f'Expected a 4D image tensor of shape (batch, {channels}, {image_height}, {image_width}), '
            f'got {img.ndim}D tensor of shape {tuple(img.shape)}'
        )
    _, c, h, w = img.shape
    if c != channels:
        raise ValueError(f'Expected {channels} input channels, got {c} (input shape {tuple(img.shape)})')
    if h != image_height or w != image_width:
        raise ValueError(
            f'Expected image spatial size ({image_height}, {image_width}), got ({h}, {w}). '
            'The positional embedding is sized for the image_size given at construction.'
        )

# classes

class FeedForward(Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Attention(Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = ModuleList([])

        for _ in range(depth):
            self.layers.append(ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout),
                FeedForward(dim, mlp_dim, dropout = dropout)
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)

class ViT(Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool = 'cls', channels = 3, dim_head = 64, dropout = 0., emb_dropout = 0.):
        super().__init__()
        image_height, image_width = _positive_pair('image_size', image_size)
        self.patch_size = patch_height, patch_width = _positive_pair('patch_size', patch_size)
        _check_positive_int('channels', channels)
        _check_positive_int('heads', heads)
        _check_positive_int('dim_head', dim_head)
        _check_positive_int('dim', dim)
        if not _is_int(num_classes) or num_classes < 0:
            raise ValueError(f'num_classes must be a non-negative integer (0 returns the token sequence), got {num_classes!r}')

        if image_height % patch_height != 0 or image_width % patch_width != 0:
            raise ValueError('Image dimensions must be divisible by the patch size.')

        self.channels = channels
        self.image_height, self.image_width = image_height, image_width

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width

        if pool not in {'cls', 'mean'}:
            raise ValueError('pool type must be either cls (cls token) or mean (mean pooling)')
        num_cls_tokens = 1 if pool == 'cls' else 0

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_height, p2 = patch_width),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.cls_token = nn.Parameter(torch.randn(num_cls_tokens, dim))
        self.pos_embedding = nn.Parameter(torch.randn(num_patches + num_cls_tokens, dim))

        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        self.to_latent = nn.Identity()

        self.mlp_head = nn.Linear(dim, num_classes) if num_classes > 0 else None

    def forward(self, img):
        validate_image_input(
            img,
            channels = self.channels,
            image_height = self.image_height,
            image_width = self.image_width
        )
        batch = img.shape[0]
        x = self.to_patch_embedding(img)

        cls_tokens = repeat(self.cls_token, '... d -> b ... d', b = batch)
        x = torch.cat((cls_tokens, x), dim = 1)

        seq = x.shape[1]

        x = x + self.pos_embedding[:seq]
        x = self.dropout(x)

        x = self.transformer(x)

        if self.mlp_head is None:
            return x

        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]

        x = self.to_latent(x)
        return self.mlp_head(x)
