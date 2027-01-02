# Xavier 23 | TPU v5e-8 Offline Campaign (Prepared & Locally Verified)

[T4×2 Notebook](../../notebooks/XAVIER23_T4X2_OFFLINE.ipynb) · [TPU v5e-8 Notebook](../../notebooks/XAVIER23_TPU_V5E8_OFFLINE.ipynb) · [Protocol & Runbook](../../research/green/xavier_campaigns/Xavier23/README.md) · [Checks](CHECKS.json) · [Smoke Report](SMOKE_REPORT.json) · [Sample Data Manifest](DATA_MANIFEST_SAMPLE.json)

> **Status:** Both **Kaggle `GPU T4 x2`** (`XAVIER23_T4X2_OFFLINE.ipynb`, `70,896 B`, pinned to `9623f73a`, 100% standalone with `mewto` auto-discovery) and **TPU v5e-8** (`XAVIER23_TPU_V5E8_OFFLINE.ipynb`, `58,005 B`, pinned to `559d9b86`) offline notebooks are built and verified locally. Live Kaggle execution (`20M` / `50M` full campaign) has **not** yet been run.

## Dual-GPU (`2×T4`) Addition (`9b0c23f1` → standalone `9623f73a`)
- **Notebook:** `notebooks/XAVIER23_T4X2_OFFLINE.ipynb` — `70,896` bytes (`sha256: 8c0e04f1bdf8a1414653f22dae2b237db556c4f683480474e3bcb7db0838f571`, `payload_sha256: efe6e2b2a2bccdbc593ff772fb8987e7f5a5fab3e18b4d5a17da7b51d77f632e`, `12` embedded files)
- **FP16 fix caught on RTX 4050:** `model23.py` attention mask now uses `torch.finfo(scores.dtype).min * 0.25` (prevents `c10::Half` overflow under FP16 AMP); `train23_t4.py` uses `GradScaler(init_scale=4096.0)` and separates routine dynamic-scale skips from non-finite losses.
- **Measured RTX 4050 FP16 AMP (`effective_batch=128`, `fused=True`):**
  - `20M reference` (`mb=64, ga=2`): `0.58 upd/s`, `9,545 tok/s`, `2,766.9 MB` VRAM, `skipped=0`, `nonfin=0`, `67°C`
  - `20M integrated` (`mb=64, ga=2`): `0.68 upd/s`, `11,140 tok/s`, `5,255.8 MB` VRAM, `skipped=0`, `nonfin=0`, `66°C`
  - `50M reference` (`mb=64, ga=2`): `0.88 upd/s`, `14,499 tok/s`, `5,113.1 MB` VRAM, `skipped=0`, `nonfin=0`, `65°C`
  - `50M integrated` (`mb=32, ga=4`): `0.33 upd/s`, `5,441 tok/s`, `5,554.3 MB` VRAM, `skipped=0`, `nonfin=0`, `63°C`
- **T4×2 verification:** All 4 tests in `tests23_t4.py` passed across RTX 4050 runs (`test_t4_fp16_amp_forward_backward_and_oom_safe` passed after `init_scale=4096.0`; `test_t4_interrupt_resume_and_zip_restore`, `test_t4_dual_worker_subprocess_campaign_and_audit`, and `test_t4_notebook_build_and_size` passed before canceling the redundant rerun per user request); TPU `tests23.py` (`7/7` pre-edit + `2/2` targeted post-edit), `native-audit PASS`, and `tpu-preflight` (`0` blocking defects) all passed.

## Provenance & Pinned Refs
- **Branch:** `xavier23-tpu-v5e8` (isolated worktree, no push performed)
- **Base commit (Xavier 22):** `e0fa4338213f7203d535088dc2399a8c8eff97ac`
- **Code commit (pinned by notebook):** `559d9b86aeebbfbd96cb150098549f8aa2ab57c4`
- **Canonical judge sync (`gauntlet/`):** `f498e7d38a1ef4138ef48a325d03bfbe2a6cc86e` (v4.1 `32/32 PASS`, IVIL v3.1 `41/41 PASS`)
- **Platform refs:** `anra-hexcore=ad1230e2...`, `BALAH=d0c617b4...`, `palantiri=59f8221d...`
- **Notebook:** `notebooks/XAVIER23_TPU_V5E8_OFFLINE.ipynb` — `58,005` bytes (`< 900,000` limit), `sha256: 751997a125f1652cdfc4e471bbda992ecaafb75120d1b6216b623262301a2be3`, `payload_sha256: 97c25e19944566011d12f1c88d01c09524a2405afd81ec4f3e97a6339d7ff9d0`

## Parameter-Matched Model Sizes (tied embed/lm_head, MXU-aligned)
| Scale | `reference` unique trainable params | `integrated` unique trainable params |
|---|---:|---:|
| `tiny` (smoke) | `855,559` | `938,249` |
| `20M` | `20,205,579` (`+1.03%`) | `20,739,089` (`+3.70%`) |
| `50M` | `50,366,989` (`+0.73%`) | `50,778,645` (`+1.56%`) |

## Local Verification Summary
| Check | Result |
|---|---|
| `pytest -v tests23.py` | **7 passed in 64.56s** (exposure contract + 6 invalid ledgers, tokenizer roundtrip/vocab fork, dedup/packing + full-mode guard, causality/sham/cache parity, per-file TPU hygiene + U0000 gate, interrupt-resume exact parity + GAUNTLET v4.1/IVIL v3.1, sandbox files + notebook size) |
| `palantiri native-audit` | **PASS** |
| `palantiri tpu-preflight --mode sweep_8way` | **PASS** (`0` blocking defects across all 8 runtime files; `hbm_estimated_total_gb=2.4735 / 16.0 GB`, `single_notebook_feasible=true`) |
| Per-file `audit_tpu_xla_hygiene` warnings | `train23.py`: `1` (`RAW_TORCH_SAVE_ON_TPU` L50; `.item()` logging hoisted to `_extract_scalar_metrics`); `eval23.py`: `3`; `model23.py`: `6`; all other 6 files: `0` |
| RTX 4050 BF16 spot-checks | `20M_ref=8.4202` (`278.1 MB`, `43°C`), `20M_int=8.3925` (`452.0 MB`, `44°C`), `50M_ref=8.4289` (`447.5 MB`, `44°C`), `50M_int=8.4542` (`603.7 MB`, `44°C`) |
| Real-data offline smoke (`dolly15k` + `oasst1`, outside Git) | `2` tiny jobs done, `pending=[]`; Stage 0 `4 PASS / 0 FAIL / 0 ADAPTER_ERROR`, Stage 1 `5 PASS / 11 FAIL / 0 ADAPTER_ERROR` (10-update untrained tiny smoke), Stage 2 `2 PASS / 0 FAIL / 0 ADAPTER_ERROR`; `audit23.py` PASS on both `XAVIER23_RESULTS.zip` (`97,899 B`) & `XAVIER23_MODELS.zip` (`11,870,943 B`) |

*Note on `DATA_MANIFEST_SAMPLE.json`:* That sample manifest (`21,417` input → `21,268` unique records; `train=50,934` windows / `6,519,552` valid targets) was produced before the `skip_special_tokens=False` fix in `tokenizer23.py`, so it displays `"roundtrip_exact_rate": 0.0`. The current `tokenizer23.py` passes `roundtrip_exact_rate == 1.0` in `pytest`. Re-run `prepare_data23.py --mode full` once before uploading Kaggle dataset shards.

## Kaggle TPU v5e-8 Runbook (Offline)
1. **Prepare real shards locally (Internet enabled once):**
   `python -B research/green/xavier_campaigns/Xavier23/prepare_data23.py --mode full --sources dolly15k,oasst1 --out <dir>`
   (Optionally add `simplewiki`; pure stdlib downloader sends a compliant `User-Agent`.)
2. **Upload `<dir>` as a Kaggle Dataset** containing `DATA_MANIFEST.json`, `tokenizer_artifact.json`, and `shard_*.npz`.
3. **Upload `notebooks/XAVIER23_TPU_V5E8_OFFLINE.ipynb`**, select **TPU v5e-8**, attach the dataset under **Add Input**, keep `MODE = 'full'` and `XLA_PERSISTENT_CACHE_PATH = '/tmp/xla_cache'`, and click **Run All** (no Internet required).
4. **Download & audit outputs:** `XAVIER23_RESULTS.zip`, `XAVIER23_MODELS.zip`, `SUMMARY.json`, `MEASURED_EXPOSURE_LEDGER.json`, and `PENDING_QUEUE.json`. Verify with `audit23.py` and `exposure.py --check`.

## Unresolved Cloud Items
- Live Kaggle TPU v5e-8 campaign execution (`20M`: `37,500` updates / `50M`: `93,750` updates, seeds `2003` & `2011`, `reference` vs `integrated`, exact 2.5× paired exposure).
- Real TPU compile count, XLA step latency, HBM utilization, and throughput metrics.
