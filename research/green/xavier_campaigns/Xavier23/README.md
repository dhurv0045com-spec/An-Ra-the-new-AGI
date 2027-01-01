# Xavier 23 | TPU v5e-8 Offline Campaign

Real causal Byte-Level BPE (`vocab=4096`) Language Model & Continual Intelligence study comparing parameter-matched `20M` and `50M` (`reference` vs `integrated`) on Kaggle TPU v5e-8 (`SWEEP_8WAY` default, `SPMD_8CHIP` option).

## 1. Prepare Real Data Offline (once)
```sh
python -B prepare_data23.py --mode full --sources dolly15k,oasst1 --out /path/to/x23_data
```
Upload `/path/to/x23_data` (containing `DATA_MANIFEST.json`, `tokenizer_artifact.json`, and `shard_*.npz`) as a Kaggle Dataset. No Internet is needed during Run All.

## 2. Run on Kaggle TPU v5e-8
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
