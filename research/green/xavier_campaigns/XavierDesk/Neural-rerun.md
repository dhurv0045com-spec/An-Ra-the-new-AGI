# Xavier Desk | Local evidence review

I used CPU-only, read-only inspection. No model training or code from the archives was executed.

## X16_RULE_EVIDENCE.zip

absolute — familiar 132/1024, held offsets 142/1536, held slopes 173/1408
relative — familiar 1024/1024, held offsets 1536/1536, held slopes 0/1408

relative led on familiar with 1024/1024 correct. relative led on held offsets with 1536/1536 correct. absolute led on held slopes with 173/1408 correct. These counts describe the saved runs only.

Directory fingerprint `a0b39c9fa9f34bb3e393083384600658c96bb2cfeb944c6f9035422e16a0d777`

### Local neural rerun

Xavier Desk step predictor, seed 31. familiar 512/512, held offsets 768/768, held slopes 704/704. This uses a built-in cyclic rule assumption. New wiring may fail.

Model SHA-256 `c290f32861534ce6e22ff12a1428407e4957b447e75964cc0f926f6c9c70ef7c`

Panels SHA-256 `ec59d319f9cb1fbeb0871e61fcc4b08b14abe356aa1e86236508428bd189a611`

Totals pool predictions across seeds. They do not count independent worlds. The rows below show each saved run.

| Arm | Seed | Panel | Hits | Cases |
|---|---:|---|---:|---:|
| absolute | 16201 | familiar | 61 | 512 |
| absolute | 16201 | held_offsets | 77 | 768 |
| absolute | 16201 | held_slopes | 81 | 704 |
| absolute | 16202 | familiar | 71 | 512 |
| absolute | 16202 | held_offsets | 65 | 768 |
| absolute | 16202 | held_slopes | 92 | 704 |
| relative | 16201 | familiar | 512 | 512 |
| relative | 16201 | held_offsets | 768 | 768 |
| relative | 16201 | held_slopes | 0 | 704 |
| relative | 16202 | familiar | 512 | 512 |
| relative | 16202 | held_offsets | 768 | 768 |
| relative | 16202 | held_slopes | 0 | 704 |

Scores were recounted from stored predictions and labels. Embedded checksums matched.

- CHECKSUMS.json  `d87b3a3533e092acb6af2b2d7680d119e8f8e8212c3945655c583a55562b5835`
- panels.json  `ec59d319f9cb1fbeb0871e61fcc4b08b14abe356aa1e86236508428bd189a611`
- absolute_16201/result.json  `3412d86af89eb892d67a115a2fc38bdf31c8e6a6f2502e3dc616269029b0de90`
- absolute_16202/result.json  `a252593f9676d0849b075a1a1d183cf1e2efb6558e02ca4fb7aaa2d2e58725d0`
- relative_16201/result.json  `64052316c7d1886666aee39a6e0c46d0057302a2da7bcc2f8861b249e492b240`
- relative_16202/result.json  `04224529d43d0fd98532b8545e0d75af965df03c66a7c07d26eaf0bf7f67827e`

## Interpretation

Compare only like panels and scoring rules. No winner is inferred across archives. Embedded hashes check consistency, not provenance.

## Action log

- inventory
- save report requested
- X16_RULE_EVIDENCE.zip | score rules — estimated 50%, observed evidence
