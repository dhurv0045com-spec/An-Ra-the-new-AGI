# Xavier Desk | Local evidence review

I used CPU-only, read-only inspection. No model training or code from the archives was executed.

## X16_RULE_EVIDENCE.zip

absolute — familiar 132/1024, held offsets 142/1536, held slopes 173/1408
relative — familiar 1024/1024, held offsets 1536/1536, held slopes 0/1408

relative led on familiar with 1024/1024 correct. relative led on held offsets with 1536/1536 correct. absolute led on held slopes with 173/1408 correct. These counts describe the saved runs only.

Directory fingerprint `a0b39c9fa9f34bb3e393083384600658c96bb2cfeb944c6f9035422e16a0d777`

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

## X16_ASTRA_REPAIR_EVIDENCE.zip

control — replay 448/482, fresh 336/1280
paired — replay 426/482, fresh 342/1280

control led on replay with 448/482 correct. paired led on fresh with 342/1280 correct. These counts describe the saved runs only.

Directory fingerprint `cad8874546f21895669d7b88b02208c5c9a498651aa4e2bba72ada3575d241c5`

Totals pool predictions across seeds. They do not count independent worlds. The rows below show each saved run.

| Arm | Seed | Panel | Hits | Cases |
|---|---:|---|---:|---:|
| control | 16201 | replay | 225 | 241 |
| control | 16201 | fresh | 172 | 640 |
| control | 16202 | replay | 223 | 241 |
| control | 16202 | fresh | 164 | 640 |
| paired | 16201 | replay | 219 | 241 |
| paired | 16201 | fresh | 184 | 640 |
| paired | 16202 | replay | 207 | 241 |
| paired | 16202 | fresh | 158 | 640 |

Scores were recounted from stored predictions and labels. Embedded checksums matched.

- SHA256SUMS.json  `4041d4b3eb72efcbabed44003e1e79858d9d88ee5ffa0d1ca6b6ca8de262819a`
- test_cases.json  `17d85962be5d7d13cb5262c382940d1d7babd68b442153add05be843b3b01387`
- control_16201/result.json  `c29b7346e3a06251746e0a7d93a9cc5f198c097e12dfcc0fa8c8a54f7cee8e62`
- control_16202/result.json  `0b119b13f86e19bbaa3fc90b820e195f5435969030604b9e58ee5a66afde616a`
- paired_16201/result.json  `1ef38690aa6fb3f427c67d631d3c669ba10b7509bfd6e7b9860ce8ca6df26ba6`
- paired_16202/result.json  `74bb87c806f7f2b5ffc3cf4f029d19b98988315429664d83656cb2937687c8bd`

## X16_ASTRA_V3_STATE.zip

The manifest lists 10 of 10 jobs complete. Accuracy is unknown from this evidence.



Directory fingerprint `5bd82fc29f28344eec816ba0e9bc4ec4093686f0791bb0e16a2c0fdae76b55f8`

- RUN_MANIFEST.json  `c600b005eb95867f24d960e5cd0e935b31d6a5da94657dc1c67e489ee1ebd8f5`

## Interpretation

Compare only like panels and scoring rules. No winner is inferred across archives. Embedded hashes check consistency, not provenance.

## Action log

- inventory
- CPU only and sources read-only
- inventory
- inventory
- X16_RULE_EVIDENCE.zip | score rules — estimated 50%, observed evidence
- X16_ASTRA_REPAIR_EVIDENCE.zip | score replay — estimated 50%, observed evidence
- X16_ASTRA_V3_STATE.zip | read manifest — estimated 50%, observed evidence
