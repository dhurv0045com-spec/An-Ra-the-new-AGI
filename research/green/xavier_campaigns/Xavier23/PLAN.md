# Xavier 23 — Registered Plan (TPU v5e-8 Offline Campaign)

## 1. Resolved Source & Platform Pins
- **Base Xavier 22:** `e0fa4338213f7203d535088dc2399a8c8eff97ac` (on Xavier 21 `fa35688a`, Xavier 20 `ad1230e2`)
- **Palantiri Level 10:** `59f8221dac22364213af1e6606e709f67a82325a`
- **GAUNTLET v4.1 (32 testers) + IVIL v3.1 (41 probes):** `f498e7d38a1ef4138ef48a325d03bfbe2a6cc86e` (synced verbatim into `gauntlet/`)
- **BALAH Reference:** `d0c617b4d5ca343ea9300ae731700a1672b24eaa` (commit `95cca694`: 10-pillar DIA, recency-decay KV, sham A02 fix)

## 2. Hard Paired Exposure Contract (`exposure.py`)
- Effective batch: `128` (`4` real text updates : `1` skill update)
- Physical bucket: `144` (`input_ids`, `labels`, `loss_mask`, `doc_ids`) guaranteeing **EXACTLY `128` valid loss-bearing next-token targets** per packed real window (surplus carried forward across documents; cross-doc boundaries masked).
- `20M`: `37,500` updates (`3,840,000` real windows = `491,520,000` valid target tokens, `960,000` skill episodes).
- `50M`: `93,750` updates (`9,600,000` real windows = `1,228,800,000` valid target tokens, `2,400,000` skill episodes) — **exact `2.5×`**.
- Shared prefix `0..37,500` verified by SHA-256 over ordered `(input_ids, labels, loss_mask, source_ids, sample_ids)`.

## 3. Verified Human-Authored Corpora (`prepare_data23.py`)
- `databricks/databricks-dolly-15k` (`rev=bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`, `CC-BY-SA-3.0`)
- `OpenAssistant/oasst1` (`rev=fdf72ae0827c1cda404aff25b6603abec9e3399b`, `Apache-2.0`)
- Optional `wikimedia/simplewiki` (`latest-2026-12-02`, `CC-BY-SA-4.0`, compliant User-Agent)
- Split by `(source_family, doc_id/thread_id)` BEFORE windowing into `train / val / test / sealed_confirm`; exact + 5-gram near-dedup + GAUNTLET overlap screening.

## 4. Parameter-Matched Architectures (`model23.py`, `vocab_size=4096` MXU-aligned)
- `20M reference`: `20,205,579` unique trainable params (`+1.03%`)
- `20M integrated`: `20,739,089` unique trainable params (`+3.70%`)
- `50M reference`: `50,366,989` unique trainable params (`+0.73%`)
- `50M integrated`: `50,778,645` unique trainable params (`+1.56%`)
