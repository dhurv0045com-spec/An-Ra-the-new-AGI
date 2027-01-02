# Xavier 23 | TPU v5e-8 Offline Campaign

Real causal Byte-Level BPE (`vocab=4096`) Language Model & Continual Intelligence study comparing parameter-matched `20M` and `50M` (`reference` vs `integrated`) on Kaggle TPU v5e-8 (`SWEEP_8WAY` default, `SPMD_8CHIP` option).

## 1. Prepare Real Data Offline (once)
```sh
python -B prepare_data23.py --mode full --sources dolly15k,oasst1 --out /path/to/x23_data
```
Upload `/path/to/x23_data` (containing `DATA_MANIFEST.json`, `tokenizer_artifact.json`, and `shard_*.npz`) as a Kaggle Dataset. No Internet is needed during Run All.

## 2. Run on Kaggle `GPU T4 x2` (Recommended — Dual-GPU Process-Parallel)
1. Upload `notebooks/XAVIER23_T4X2_OFFLINE.ipynb` (`67,720 B`, default `MODE='full'`, `JOB_FILTER='all'`).
2. Select **GPU T4 x2** accelerator and attach the prepared dataset under **Add Input**.
3. Click **Run All**. Both T4 GPUs run isolated OS worker processes (`CUDA_VISIBLE_DEVICES=0` / `1`) with dynamic LPT work-stealing (`50M integrated` → `50M reference` → `20M integrated` → `20M reference`).
   - Set `CYCLES = 1500` for a shorter 2.5× matched run, or leave `CYCLES = None` (`7500`) with automatic multi-session resume via `XAVIER23_T4_RESUME.zip`.
   - To resume a partial run, attach `XAVIER23_T4_RESUME.zip` under **Add Input** and click **Run All**.
   - To split across two Kaggle T4×2 accounts (4×T4), set `JOB_FILTER = 'seed2003'` and `JOB_FILTER = 'seed2011'`.
4. Download `XAVIER23_RESULTS.zip`, `XAVIER23_MODELS.zip`, and `XAVIER23_T4_RESUME.zip`.

## 2b. Run on Kaggle TPU v5e-8 (Alternative)
1. Upload `notebooks/XAVIER23_TPU_V5E8_OFFLINE.ipynb` (`< 900 KB`, default `MODE='full'`).
2. Select **TPU v5e-8** accelerator and attach the prepared dataset under **Add Input**.
3. Click **Run All**. Keep `XLA_PERSISTENT_CACHE_PATH=/tmp/xla_cache`.
4. Download `XAVIER23_RESULTS.zip` and `XAVIER23_MODELS.zip` (embeds results + `predict23.py` demo).

## 3. Standalone Inference Demo
```sh
python -B predict23.py --ckpt path/to/final.pt --tokenizer path/to/tokenizer_artifact.json
```

## 4. Verify & Audit
```sh
python -B tests23.py
python -B audit23.py /path/to/XAVIER23_RESULTS.zip
python -B exposure.py --check /path/to/MEASURED_EXPOSURE_LEDGER.json
```

*Honesty note:* All local CPU/GPU checks carry `TPU_RUNTIME_UNMEASURED_ON_NON_TPU_HOST` until executed on live Kaggle TPU v5e-8 hardware.
