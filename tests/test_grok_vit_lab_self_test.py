"""Offline CPU self-tests for LevelUpWorldHub/grok-vit-lab.

Verifies core ViT / SimpleViT forward passes, patch-embedding shapes, cls vs mean
pooling, regression tests for the hardening patches, and the integrity of the
evidence, memory-pack, license and notice artifacts. No network, GPU, or downloads.
"""
import json
from pathlib import Path

import pytest
import torch

from vit_pytorch import SimpleViT, ViT
from vit_pytorch.simple_vit import posemb_sincos_2d

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_SHA = '8b81f69e583023cf13010dcd3c1c3833f09505ef'

BASE = dict(image_size=32, patch_size=8, num_classes=10, dim=32, depth=2, heads=4, mlp_dim=64, dim_head=8)


def _img(batch=2, c=3, h=32, w=32):
    torch.manual_seed(0)
    return torch.randn(batch, c, h, w)


# ---------------------------------------------------------------- core forwards

def test_vit_forward_logits_shape():
    model = ViT(**BASE).eval()
    with torch.no_grad():
        out = model(_img())
    assert out.shape == (2, 10)
    assert torch.isfinite(out).all()


def test_vit_rectangular_image_and_patch():
    model = ViT(**{**BASE, 'image_size': (32, 64), 'patch_size': (8, 16)}).eval()
    with torch.no_grad():
        out = model(_img(1, 3, 32, 64))
    assert out.shape == (1, 10)
    assert model.to_patch_embedding(_img(1, 3, 32, 64)).shape == (1, 16, 32)


def test_patch_embedding_token_count_and_dim():
    model = ViT(**BASE)
    tokens = model.to_patch_embedding(_img(3))
    # 32/8 = 4 patches per side -> 16 patch tokens, each projected to dim=32
    assert tokens.shape == (3, 16, 32)
    assert model.pos_embedding.shape == (17, 32)  # 16 patches + 1 cls token


def test_cls_vs_mean_pooling():
    cls_model = ViT(**BASE, pool='cls')
    mean_model = ViT(**BASE, pool='mean')
    assert cls_model.cls_token.shape == (1, 32)
    assert mean_model.cls_token.shape == (0, 32)
    assert mean_model.pos_embedding.shape == (16, 32)
    x = _img()
    with torch.no_grad():
        assert cls_model.eval()(x).shape == (2, 10)
        assert mean_model.eval()(x).shape == (2, 10)


def test_num_classes_zero_returns_token_sequence():
    model = ViT(**{**BASE, 'num_classes': 0}).eval()
    with torch.no_grad():
        out = model(_img())
    assert out.shape == (2, 17, 32)


def test_simple_vit_forward_and_sincos_shape():
    model = SimpleViT(**BASE).eval()
    assert model.pos_embedding.shape == (16, 32)
    with torch.no_grad():
        out = model(_img())
    assert out.shape == (2, 10)
    assert torch.isfinite(out).all()


def test_backward_pass_produces_gradients():
    model = ViT(**BASE)
    loss = model(_img()).sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


# ------------------------------------------------------- bug-fix regressions

def test_regression_vit_rejects_smaller_image_instead_of_silent_pos_slice():
    model = ViT(**BASE)
    with pytest.raises(ValueError, match='Expected image spatial size'):
        model(_img(1, 3, 16, 16))


def test_regression_vit_rejects_larger_image_with_clear_error():
    model = ViT(**BASE)
    with pytest.raises(ValueError, match='Expected image spatial size'):
        model(_img(1, 3, 64, 64))


def test_regression_rejects_wrong_channels_and_rank():
    for model in (ViT(**BASE), SimpleViT(**BASE)):
        with pytest.raises(ValueError, match='input channels'):
            model(_img(1, 1, 32, 32))
        with pytest.raises(ValueError, match='4D image tensor'):
            model(torch.randn(3, 32, 32))


def test_regression_simple_vit_rejects_mismatched_spatial_size():
    model = SimpleViT(**BASE)
    with pytest.raises(ValueError, match='Expected image spatial size'):
        model(_img(1, 3, 16, 16))


def test_regression_sincos_dim4_is_finite():
    pe = posemb_sincos_2d(2, 2, 4)
    assert pe.shape == (4, 4)
    assert torch.isfinite(pe).all()
    model = SimpleViT(**{**BASE, 'dim': 4, 'dim_head': 2}).eval()
    with torch.no_grad():
        out = model(_img(1))
    assert torch.isfinite(out).all()


def test_regression_sincos_family_dim4_is_finite():
    import importlib
    checked = 0
    for name in (
        'simple_vit_with_qk_norm', 'simple_vit_with_register_tokens', 'simple_vit_with_value_residual',
        'simple_vit_with_fft', 'simple_vit_attn_residual', 'jumbo_vit', 'simple_uvit',
    ):
        mod = importlib.import_module(f'vit_pytorch.{name}')
        fn = getattr(mod, 'posemb_sincos_2d', None)
        if fn is None:
            continue
        assert torch.isfinite(fn(2, 2, 4)).all(), name
        checked += 1
    assert checked >= 3


@pytest.mark.parametrize('kwargs', [
    {'patch_size': 0},
    {'heads': 0},
    {'dim_head': 0},
    {'channels': 0},
    {'image_size': 30},
    {'num_classes': -1},
    {'pool': 'max'},
])
def test_regression_vit_constructor_validation(kwargs):
    with pytest.raises(ValueError):
        ViT(**{**BASE, **kwargs})


@pytest.mark.parametrize('kwargs', [
    {'patch_size': 0},
    {'heads': 0},
    {'dim': 30},
])
def test_regression_simple_vit_constructor_validation(kwargs):
    with pytest.raises(ValueError):
        SimpleViT(**{**BASE, **kwargs})


def test_validation_survives_optimized_mode():
    # asserts are stripped under python -O; explicit ValueError must not be.
    import ast
    import inspect
    from vit_pytorch import vit
    tree = ast.parse(inspect.getsource(vit.ViT))
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree))


# ------------------------------------------------------------- artifact integrity

def test_license_is_original_mit():
    text = (ROOT / 'LICENSE').read_text()
    assert text.startswith('MIT License')
    assert 'Copyright (c) 2020 Phil Wang' in text


def test_notice_credits_upstream():
    text = (ROOT / 'NOTICE').read_text()
    assert 'Phil Wang' in text
    assert 'https://github.com/lucidrains/vit-pytorch' in text
    assert UPSTREAM_SHA in text
    assert 'MIT' in text


def test_evidence_json_schema():
    ev = json.loads((ROOT / 'EVIDENCE.json').read_text())
    for key in (
        'republished_repo', 'upstream_url', 'upstream_commit_sha', 'upstream_stars',
        'upstream_forks', 'upstream_last_commit_utc', 'license_spdx', 'before_after_summary',
    ):
        assert key in ev, key
    assert ev['upstream_url'] == 'https://github.com/lucidrains/vit-pytorch'
    assert ev['upstream_commit_sha'] == UPSTREAM_SHA
    assert ev['upstream_stars'] == 25600
    assert ev['upstream_forks'] == 3486
    assert ev['license_spdx'] == 'MIT'
    assert ev['republished_repo'] == 'LevelUpWorldHub/grok-vit-lab'
    assert (ROOT / 'EVIDENCE.md').exists()


def test_memory_pack_schema():
    mp = json.loads((ROOT / 'memory_pack.json').read_text())
    for key in (
        'repo_full_name', 'source_url', 'stars', 'forks', 'last_commit_date', 'license_spdx',
        'license_status', 'cluster', 'category', 'reasoning_pattern', 'modality',
        'source_platform', 'agent_paradigm', 'tool_use_pattern', 'grok_learning_path',
        'evidence_links',
    ):
        assert key in mp, key
    assert mp['source_url'] == 'https://github.com/lucidrains/vit-pytorch'
    assert mp['modality'] == 'vision'
    assert mp['license_spdx'] == 'MIT'
    assert isinstance(mp['grok_learning_path'], list) and mp['grok_learning_path']
    assert isinstance(mp['evidence_links'], list) and mp['evidence_links']
    assert (ROOT / 'MEMORY_PACK.md').exists()
