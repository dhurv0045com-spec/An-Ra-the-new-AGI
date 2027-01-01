# Xavier 23 | TPU v5e-8 Offline Campaign (Prepared & Locally Verified)

[Notebook](../../notebooks/XAVIER23_TPU_V5E8_OFFLINE.ipynb) · [Protocol & Runbook](../../research/green/xavier_campaigns/Xavier23/README.md) · [Checks](CHECKS.json) · [Smoke Report](SMOKE_REPORT.json) · [Sample Data Manifest](DATA_MANIFEST_SAMPLE.json)

> **Status:** `TPU_RUNTIME_UNMEASURED_ON_NON_TPU_HOST` — Implementation, canonical judge sync, real-corpus smoke run, RTX 4050 BF16 spot-checks, and pinned offline notebook (`58,005 B`) are complete and verified locally. Live Kaggle TPU v5e-8 training (`20M` / `50M` full campaign) has **not** yet been run.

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
