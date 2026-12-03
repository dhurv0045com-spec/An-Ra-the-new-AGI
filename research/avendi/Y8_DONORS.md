# Y8 donor custody and recovery

## Inventory and disposition

The local archive inventory was taken from `C:\Users\ankit\Downloads` on 2026-12-03. The immutable archives were read only.

| Archive | Local status | Pinned SHA-256 | Use |
|---|---|---|---|
| `AVENDI_Y7_Y4_Y5_FULL.zip` | Available, 1,326,751,912 bytes | `f82c4f127d5efc222701c34545ef98e23f87713c34805ec436ff9008aab14674` | Y7 development evidence/checkpoints; X1/X2/X4 donor source |
| `AVENDI_Y4_FULL.zip` | Available, 4,503,835,147 bytes | `7d006b2e72c18ed5a763d873cb23c5bba053e6ce8426c79ad13cb1857c2bb4a1` | Historical Y4 checkpoint source |
| `AVENDI_Y5_FULL.zip` | Available, 362,133,665 bytes | `f144523c0e3f7822e53c6516913a3840a0ca2a5be9cc15105defd28526146797` | Historical Y5 checkpoint source |
| `AVENDI_Y6_FULL.zip` | Not found in the local Downloads inventory | `1edf8403508888f7ad00d2a3e669f44262aa0be412f4dcd11bc21e0e902bf4e4` | Cannot restore historical Y6 checkpoints here |

The Y7 owner run is partial: it completed 75/84 development dispositions, while all 9 remaining development jobs were pending because the original Y4/Y5 inputs were not mounted in that run. Its global confirmation lock never opened and it contains no Y7 confirmation records. The locally named Y7 archive contains the successful X1-crossed, X2-engineered, and X4-VOI development artifacts; Y4 and Y5 are separate archives. No Y7 confirmation result is inferred from them.

Historical Y4 model code and its FULL archive are available. The curated Y4 checkpoint replay records the frozen-donor manifests and reports tensor-restore checks. Y6 model code and result summaries are available, but the Y6 FULL archive is absent from this local inventory; its checkpoint cannot be restored or independently replayed from the files found.

## Recovered Y7 X4 checkpoints

The named latest checkpoint for each X4 seed has `global_update = 384`, source commit `8d18c1e68cfa9e17f638f9d952cb5d0ed75ca33b`, and model spec SHA-256 `24dcaa5a0927c42dc1ce76e73e859f0b456bfe374c940ab18012445cccab1f59`. The loader verifies the outer archive SHA, unique ZIP names, the exact lineage `LATEST`, manifest digest and lineage, update count, source commit, and `model.bin` byte size and SHA-256 before `torch.load(..., weights_only=True)` and strict model-state restoration.

| Seed | Lineage | Latest manifest SHA-256 | Model payload SHA-256 |
|---:|---|---|---|
| 7 | `X4-voi-s7` | `268a07421fcde6d6ee854645b276b0c11e6c0bf920ecfcd8f78ad5324e017a6f` | `53d10f245a9b95cef56632041d5c26b15fc89f199c24cece55c9cee754b8d097` |
| 19 | `X4-voi-s19` | `1bc9d73eb4471eae24173f3153045f671eca3774e1885433fbc758f58f7c1783` | `3266001308b5d232c06fb3c713b01a8b59cd7b25f2eefb104c95cdfa2ac816e7` |
| 41 | `X4-voi-s41` | `35c68d6fca09b5f91aa7067a688a6e4e35b9116f2e28fec39233a05cabfa319f` | `ded2508eaedfe41881f7e87d7a4618682ca429ba6b01e6f7e7f603f4ddbea6f2` |

The X1 crossed and X2 learned-evidence lineages are also restorable through `load_named_weights(archive, lineage, expected_updates=..., expected_source=...)`. X1 crossed used 768 updates; X2 learned evidence used 192. X2 engineered has no trained checkpoint: the fresh evaluator restores the exact X1 parent and replaces the stopping head with the registered engineered rule, matching the Y7 evaluation path.

| Seed | X1 crossed manifest / model SHA-256 | X2 learned-evidence manifest / model SHA-256 |
|---:|---|---|
| 7 | `44f48de171de82dfadd99bb6db16ef3e4a5a25e7df253a8c0393dfdb98c3b724` / `3ca8e786bc273f8de924a8332de452a46d321cf12b9cda61fba55ba4ee534b8a` | `041c3e4b9645f5675ebac5de8f594aea932dc73d8a4c0a4d7636e82e1749ee44` / `20cfe9ab814e69ee30a56ae0086aeaf01246816d9327da3aa20d8b1f2b17d2fe` |
| 19 | `bbe9f6f327e009f813784c8fbee267124af2554c95490db1330f70d8d999c5a2` / `acb4aefbb95633523e87b9468a6d1706d6521974ce3c639fef199916c2412b3f` | `ddcc8be1d467131da0a0b99c7ebc9349776ce3e1ac952c232a7edf9d10742410` / `d00f80a6cba918bd7f13c2f74fe5cd5919c250117cce1c2fea9bca155355c697` |
| 41 | `cee247b4cc24dc476a30317cf3f020b35e15e03afa1ddf594fd986d7a2be9178` / `f763ec4942655b0d6f333ce4a9761608c4a6eb54e02d01a8ade07d4881e78b56` | `d4226aff6dd21f7dfe894a252ebda42a0b9f56b3908202ba39c6af08effa3faf` / `423666b95dcd9a16bf65cde643950bd12a5f06e53cbe9b73840ede18fa51f1b1` |

## Callable verification and evaluation

```python
from experiments.avendi_y8.donors import load_voi, load_named_weights, foundation, confirm

model = load_voi(archive_path, seed=7, device="cpu")
weights, provenance = load_named_weights(
    archive_path, "X1-crossed-s7", expected_updates=768,
    expected_source="8d18c1e68cfa9e17f638f9d952cb5d0ed75ca33b",
)
dev = foundation(seed=7, archive=archive_path, device="cpu")
held_out = confirm(seed=7, archive=archive_path, device="cpu", lock_path=lock_path)
```

`foundation` freshly runs X1 crossed transitions, X2 engineered stopping, and X4 VOI on the saved development grids. It compares stable per-row predictions against the archived owner receipts, including X4 action and all three observation choices. The X1 transition-only premature-stop field is omitted from parity because the Y7 report documents that scorer field as defective in transition-only mode. On 2026-12-03 all three seeds reproduced all 2,560 X1 rows, all 2,560 X2 rows, and all 20 X4 rows exactly, with every saved summary metric matched.

`confirm` first requires a tamper-checked Palantiri `ConfirmLock` in `UNLOCKED` state. Its entire required cohort must be exactly `foundation-7`, `foundation-19`, and `foundation-41`, with source and protocol identities. The unlock receipt must validate. Only after this check does the function generate Y7 confirm episodes and run X1/X2 inference. X4 uses a new deterministic continuous 5-by-5 cost/reliability grid from RNG seed `20261203`, distinct from the Y7 dev and confirm grids. The result includes per-case X1/X2 evidence rows. No such lock was supplied during this audit, so `confirm` was not run.

Command line:

```powershell
python -m experiments.avendi_y8.donors inventory C:\Users\ankit\Downloads
python -m experiments.avendi_y8.donors qualify C:\Users\ankit\Downloads\AVENDI_Y7_Y4_Y5_FULL.zip --device cpu
python -m experiments.avendi_y8.donors confirm C:\Users\ankit\Downloads\AVENDI_Y7_Y4_Y5_FULL.zip 7 --lock <unlocked-CONFIRM_LOCK.json> --device cpu
```

## Verification state

The focused donor unit tests pass (`7 passed`), covering pinned checkpoint restore, update/source mismatch rejection, manifest tamper rejection, Y4/Y6 archive inventory, refusal before unlock, and successful validation of a real Palantiri unlock receipt. The full three-seed development qualification completed on CPU with `all_qualified = true`; X1/X2/X4 raw-row parity was exact for all seeds. Confirmation remains pending the coordinator's completed foundation cohort and unlocked lock file.
