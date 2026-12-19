# V9.4 release check | 2026-12-16

Source df5efe94e58f42f071e3af1711cb654f0f635143 on Elendril. All five notebooks passed nbformat validation and executed all cells with authorization off in separate Python processes using the pinned GitHub checkout. Palantiri doctor returned GREEN_SIGNAL. Both parent-dependent preflights verified 42 weights from the local V9.3 FULL via V94_PARENTS. Registry sizes were 93, 75, 30, 12 and 2. No campaign jobs ran.

143 local tests passed across V9.2, V9.3 and V9.4. The five release checks also passed separately after switching the delivery-cell test harness to runpy. These exercise genuine notebook generation and synthetic status and checksum fixtures. Recovery tests include a tiny interrupted CPU run, chunked FULL, mismatched source rejection, fresh-process resume and optimizer parity. Ruff check and format check passed.

Outstanding on Kaggle: mounted input discovery, GPU numerical parity, actual throughput, output storage headroom, large-state restore and persistence across saved sessions. Verify a saved PARTIAL on a fresh session before depending on recovery for long runs. Only a verified COMPLETE per volume closes that volume. No scientific outcome yet.

## Notebook SHA-256

- ELENDRIL_V94_BILLION_KAGGLE_T4X2.ipynb  `0ec7e2bf81d04dce821802da9eca897be9a4aa9f0dab12ca044ff6974258d37d`
- ELENDRIL_V94_CORE_KAGGLE_T4X2.ipynb  `13ec974442609c3909a9318b7f67e6fb73512d81c218e526f104bca71595db59`
- ELENDRIL_V94_GEOMETRY_KAGGLE_T4X2.ipynb  `7b9bf057893cc46262ab9a6196db476f64a3af0e8ec4cf13f6cf0a4bb6d0238f`
- ELENDRIL_V94_RETENTION_KAGGLE_T4X2.ipynb  `cf0246dae12fe563308ffe8e0e9e0b38feb76f16e125f9fe90e6e61a069e22c3`
- ELENDRIL_V94_SCALE_KAGGLE_T4X2.ipynb  `069af6f6c87efa6ae9be5a0c16cb4a2940b4bb3fbb140caf9444954de9f82e74`
