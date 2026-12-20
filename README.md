# Grok ViT Lab

**Hardened, modernized Vision Transformer Lab (ViT, SimpleViT, and variants) adapted from [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch) for learning AI innovation with Grok.**

Republished by LevelUpWorldHub as part of the AI Repo Scout OS pilot batch (Pilot #2, Computer Vision / Deep Learning). The Python import name stays **`vit_pytorch`**, so existing code keeps working:

```python
import torch
from vit_pytorch import ViT, SimpleViT

v = ViT(image_size=256, patch_size=32, num_classes=1000, dim=1024, depth=6, heads=16, mlp_dim=2048)
print(v(torch.randn(1, 3, 256, 256)).shape)  # torch.Size([1, 1000])
```

## Credits

Original project: **vit-pytorch** by **Phil Wang (lucidrains)** — https://github.com/lucidrains/vit-pytorch — MIT License, `Copyright (c) 2020 Phil Wang`. The original license is preserved verbatim in [`LICENSE`](LICENSE); modifications are summarized in [`NOTICE`](NOTICE). The upstream README is kept as [`README_UPSTREAM.md`](README_UPSTREAM.md).

Upstream snapshot: commit `8b81f69e583023cf13010dcd3c1c3833f09505ef`, 25,600 stars, 3,486 forks, last commit 2026-12-19 15:51 PT. See [`EVIDENCE.md`](EVIDENCE.md) / [`EVIDENCE.json`](EVIDENCE.json).

## What changed (before → after)

| Area | Before (upstream) | After (grok-vit-lab) |
|---|---|---|
| Undersized input | `ViT` silently accepted images smaller than `image_size` (positional embedding sliced with `pos_embedding[:seq]`) | `ValueError: Expected image spatial size (H, W), got (h, w)` |
| Oversized / wrong-channel / 3D input | cryptic `RuntimeError` or einops `KeyError: 3` | clear `ValueError` naming expected vs actual shape |
| SimpleViT `dim=4` | sincos positional embedding divided by `dim // 4 - 1 == 0` → **NaN** outputs | finite embeddings via `max(dim // 4 - 1, 1)` (also in 17 SimpleViT-family modules) |
| Invalid constructor args | `patch_size=0` / `heads=0` → `ZeroDivisionError`; `num_classes=-1` silently treated as 0 | explicit `ValueError` |
| Validation style | `assert` (removed under `python -O`) | `ValueError` (always enforced) |
| Packaging | deprecated license table/classifier warnings; pytest collected repo root; Python ≥ 3.8 | PEP 621 SPDX `license = "MIT"`, Python ≥ 3.11, pytest limited to `tests/`, ruff config |
| CI | none upstream | CPU-only GitHub Actions on Python 3.11 & 3.12 |

## Quickstart

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[test]"
```

## Self-tests

```bash
ruff check vit_pytorch/vit.py vit_pytorch/simple_vit.py tests
pytest -v
```

`tests/test_grok_vit_lab_self_test.py` checks ViT/SimpleViT forward shapes, patch-embedding token counts, `cls` vs `mean` pooling, regression cases for every fix above, and the integrity of `EVIDENCE.json`, `memory_pack.json`, `LICENSE`, and `NOTICE`. Everything runs offline on CPU.

## Grok-tutor learning path

Full pack: [`MEMORY_PACK.md`](MEMORY_PACK.md) / [`memory_pack.json`](memory_pack.json).

1. **Prerequisites:** ask Grok to review PyTorch `nn.Module`, image tensor layout `(B, C, H, W)`, and self-attention (Q, K, V).
2. **Patch embedding:** have Grok explain the `Rearrange` line in `vit_pytorch/vit.py` and compute patch count for 256×256 images with patch size 32.
3. **Tokens & positions:** why ViT prepends `cls_token` and adds learned `pos_embedding`; how SimpleViT uses fixed 2D sincos embeddings and mean pooling.
4. **Attention blocks:** walk `Attention.forward` and `Transformer.forward` (pre-norm, softmax attention, residuals, MLP).
5. **Pooling & head:** `pool='cls'` vs `pool='mean'`, and `num_classes=0` returning token sequences.
6. **Hardening lessons:** why `pos_embedding[:seq]` hid undersized inputs and why `dim == 4` produced NaNs; run the self-tests.
7. **Go further:** explore `vit_pytorch/mae.py` or `vit_pytorch/dino.py` with Grok.

## License

MIT — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
