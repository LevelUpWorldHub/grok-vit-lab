# Evidence — LevelUpWorldHub/grok-vit-lab

| Field | Value |
|---|---|
| Republished repo | https://github.com/LevelUpWorldHub/grok-vit-lab |
| Original source | https://github.com/lucidrains/vit-pytorch |
| Original author | Phil Wang (lucidrains) |
| Upstream commit cloned | `8b81f69e583023cf13010dcd3c1c3833f09505ef` |
| Stars (at discovery) | 25,600 |
| Forks (at discovery) | 3,486 |
| Last upstream commit | 2026-12-19T23:51:29Z (2026-12-19 15:51 PT) |
| License | MIT (original LICENSE preserved verbatim) |
| License status | permissive — modification and redistribution permitted with notice |
| Discovery rank / score | #14 / 79.54 (Computer Vision cluster) |

## Baseline findings (before)

1. `vit_pytorch/vit.py:127` — ViT **silently accepted images smaller than `image_size`**: `x + self.pos_embedding[:seq]` truncated the positional embedding, so a `(1,3,16,16)` input to a 32×32 model returned `(1,10)` logits.
2. `vit_pytorch/vit.py:127` — a larger image failed with cryptic `RuntimeError: The size of tensor a (65) must match the size of tensor b (17)`.
3. `vit_pytorch/vit.py:120` / `simple_vit.py:113` — wrong channel count gave a cryptic LayerNorm `RuntimeError`; a 3D input gave einops `KeyError: 3`.
4. `vit_pytorch/simple_vit.py:15` — `posemb_sincos_2d` divides by `(dim // 4 - 1)` = 0 when `dim == 4`; positional embedding and SimpleViT outputs became **NaN**. Same formula in 17 other SimpleViT-family modules.
5. `vit_pytorch/vit.py:89` — `patch_size=0` raised `ZeroDivisionError: integer modulo by zero`.
6. `vit_pytorch/vit.py:55` — `heads=0` built zero-width attention and failed at forward with `ZeroDivisionError`.
7. `vit_pytorch/vit.py:116` — `num_classes=-1` was silently treated as `0` (returns token sequence).
8. `vit_pytorch/vit.py:91,96`, `simple_vit.py:14,86` — validation used `assert`, stripped under `python -O`.
9. `pyproject.toml` — deprecated `license = { file = ... }` table and license classifier (setuptools BuildBackendWarning, removal deadline 2027-02-18); pytest `testpaths` included repo root; no upstream CI workflow.
10. Ruff default rules: 395 findings across `vit_pytorch/` and `tests/` (style-heavy); baseline `pytest`: **6 passed**.

## Changes (after)

- `vit_pytorch/vit.py`: new `validate_image_input()`; `ViT.forward` raises clear `ValueError` for non-4D input, wrong channels, or any spatial size ≠ configured `image_size`. Constructor asserts → `ValueError`; non-positive `image_size`/`patch_size`/`channels`/`heads`/`dim_head`/`dim` and negative `num_classes` rejected.
- `vit_pytorch/simple_vit.py`: same forward validation; sincos `dim == 4` NaN fixed with `max(dim // 4 - 1, 1)`; constructor validation hardened.
- 17 SimpleViT-family modules: same one-token sincos guard (pattern already used upstream in `attn_residual_with_dca_simple_vit.py`).
- `pyproject.toml`: distribution `grok-vit-lab`, SPDX `license = "MIT"` + `license-files`, Python ≥ 3.11, pytest limited to `tests/`, ruff config. Import name `vit_pytorch` unchanged.
- Added `tests/test_grok_vit_lab_self_test.py`, `NOTICE`, `memory_pack.json`, `MEMORY_PACK.md`, `.github/workflows/ci.yml`; upstream README kept as `README_UPSTREAM.md`.

Machine-readable copy: [`EVIDENCE.json`](EVIDENCE.json).
