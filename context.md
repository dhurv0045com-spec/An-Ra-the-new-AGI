# BALAH | Research handoff

Read [the branch guide](agent.md) and [vision](docs/BALAH/VISION_AND_FIRST_PRINCIPLES.md). The current work asks whether old evidence helps a learner buy better new evidence.

| Study | What survived testing |
|---|---|
| [Janus Nova, DIA-76](docs/BALAH/DIA76.md) | HOLD (`0/4` strict bar; all 3 mechanisms worked). Decoupled `abstain_thresh=0.75` cut real abstain to **10.42%** (shuf **81.25%**, Brier **0.2466**). Online CP (`t=96/112/128`) beat `full_passive` **+9.21 pp [4.95, 14.03]** and one-shot **+7.23 pp** (stable FA **10.42%** vs 5%). Structured `SkillBank` gained **+14.65 pp [9.93, 19.63]** returning `A→B→A` and halved novel false recalls (`12.5%→6.25%`; naive ablation **−2.70 pp**). |
| [Janus Nova, DIA-75](docs/BALAH/DIA75.md) | HOLD (`c2` PASS; `c1/c3/c4` missed). 4-tier `null` calibrated noise cleanly (**93.06%** abstention, **0.2520** Brier on 144 shuffled worlds, **0.0%** false drift alarms). Early humility beat un-gated `hbma_v2` on 96 core noisy worlds (**+1.32 pp [0.36, 2.36]**, **+6.95 pp** vs passive); DIA-74's zero-corr active drop did not replicate at `N=48`. |
| [Janus Nova, DIA-74](docs/BALAH/DIA74.md) | **ADOPT_HIERARCHICAL_V2_RESEARCH_DEFAULT** (4/4 criteria). Fast Tier-2 (`3.33e−16` diff) cut 48-step active runtime 1.78×–1.99×. Meet-in-the-Middle retrieval lifted zero-corr `parity6`+`xor_gates6` from 56.8%→100.0% clean and 47.6%→79.5% at 15% flips. On 144 noisy worlds active beat passive by +8.09 pp (54.2% vs 17.4% perfect); echo +9.70 pp (48 worlds). |
| [Janus Nova, DIA-73](docs/BALAH/DIA73.md) | HOLD (`c3` CI spanned zero at 6 reps/cell). `IncrementalBMA` hit 4.005× speedup with `0.0` EIG diff. Normalized 3-tier `hier_bma` gained +13.22 pp clean and +8.66 pp at 15% flips on higher-order families (`eps_hat` 10× lower clean), worst guard −1.30 pp. Active `hier` doubled 15% perfect worlds (23.8%→57.1%) and beat active `flat` by +2.08 pp. |
| [Janus Nova, DIA-72](docs/BALAH/DIA72.md) | HOLD (clean ceiling CI `[0.00, 2.39]`). Shared-noise table BMA gained +1.49 pp on 160 novel rules; `dense_eig_full` beat equal-label passive by +2.95 pp at 15% and +7.47 pp at 30% noise (+29.34 pp vs legacy active). Distinct-row queries neutralized echo (+8.59 pp). Test fast echo-safe EIG and order > 4 proposal mismatch next. |
| [Janus Nova, DIA-71 through DIA-71E](docs/BALAH/DIA71.md) | HOLD. Indexed Pair scored 80.74% checking 305 of 2,516 groups vs exhaustive Bayes 81.59%. Batching saved time. Fixed energy remained competitive. On 160 new rules adaptive expansion improved visits by 14.06 points over Mixed. Under noise 229 of 334 visits still missed the exact input ranking. Test table-level prediction with proposals held fixed. |
| [Janus Nova, DIA-70 through DIA-70C](docs/BALAH/DIA70.md) | HOLD. Keeping both extremes rescued a failed seed. Mirror4 reached 81.15% on 288 worlds, fixed scoring 81.14% and Bayes 81.69%. Active lost to passive. Inferring a history boundary gained 9.44 points after a switch. Test sparse group selection against exhaustive Bayes before scaling. |
| [Janus Nova, DIA-64 through DIA-69B](docs/BALAH/NOVA69.md) | HOLD. Verified 14 T4 fits and 463 follow-ups. Stage 2 mixed lifetime and job counts with halfway parents. Cohort replay cleared exposure, all depth gates still failed. On 240 new worlds, refitting selected wires gained 1.25 and 0.81 points. Compare learned evidence on the four-way collision before scaling. |
| [Janus Nova, DIA-56 to DIA-63](docs/BALAH/JANUS_NOVA.md) | Active 57K demo solved 89.76% of bits versus 82.78% passive and 88.33% symbolic. Depth did not yield consistent gains. [Usage and replay](experiments/nova/README.md). |
| [DIA-45 to DIA-55](docs/BALAH/DIA45_55.md) | Janus Prime recovered 335-338/480. HOLD after 0/48 repeated-input cases. A separate search repair reached 40-41/48 fresh cases but trailed the committee on varied operators. |
| [DIA-44](docs/BALAH/DIA44.md) | Six frozen Janus checkpoints improved with finite trust at 10% and 25% reply error. Planning fell short. Test independent versus correlated rechecks within the same three-question budget. |
| [DIA-43](docs/BALAH/DIA43.md) | Wider committee recovered 315/480 versus 277. Paired Janus inputs improved every checkpoint but trailed four-way voting overall. Test planning under unreliable purchases. |
| [DIA-01 to DIA-42 on Janus United](docs/BALAH/DIA42.md) | Frozen 20M transfer screen. Guarded extra questions improved both switches against equal-cost controls. Flex with committee questions recovered 298/480 functions against 244–245 for Janus. No sealed confirmation. |
| [DIA-41](docs/BALAH/DIA41.md) | Recent failed the main criterion. Targeted audits improved error detection. Any and Triage merit fresh tests under intermittent errors and changing final verifier reliability. |
| [DIA-40](docs/BALAH/DIA40.md) | Learned ranking passed on new functions with gains of 8.95 and 8.33 points over Guard. Keep it optional due to clean losses. Test changing source reliability. |
| [DIA-39](docs/BALAH/DIA39.md) | Isolate missed replication. A recheck helped with independent errors but hurt with echo. Test a ranking policy learned from older decisions. |
| [DIA-38](docs/BALAH/DIA38.md) | Keep Active as default. Guard flagged 53 late errors correctly and one falsely. Test verification within the same budget and with unreliable replies. |
| [DIA-37](docs/BALAH/DIA37.md) | Fixed Repair missed replication. Four adaptive questions helped twice, at five searches per world. Test late corruption with matched computation. |
| [DIA-36](docs/BALAH/DIA36.md) | Flex improved clean six-input search. Noisy five-input cases regressed. Test observation reliability during pruning on frozen transcripts. |
| [DIA-35](docs/BALAH/DIA35.md) | Context beat Wide in both cohorts. Test unknown input counts and equal CPU budgets. The final question needs independent confirmation. |
| [DIA-34B](docs/BALAH/DIA34B.md) | Refresh failed the registered gates. A targeted library fixed 20 parity misses. Test search diversity on unseen mixed compositions. |
| [DIA-34](docs/BALAH/DIA34.md) | Reordering questions helped noisy cases. Repeat missed the fixed-plan and parity gates. Test regenerating rival programs. |
| [DIA-33 and DIA-33B](docs/BALAH/DIA33.md) | Reverse search improved exact chain recovery. G02 flags weaker comparison arms. Test selecting discriminating observations next. |
| [DIA-31 and DIA-32](docs/BALAH/MERIDIAN_DIA32.md) | Verified 213 sweep rounds and 54 GPU jobs. Both model sizes passed the noise-training test. Echo width 192 seed 751 is still missing. |
| [DIA-30](docs/BALAH/DIA30.md) | Changing cycle length gained 307 exact answers, or 215 with gaps. Intact cycles lost 84. See the DIA-32 report for the later GPU parity check. |
| [DIA-26 to DIA-29](docs/BALAH/DIA26_29.md) | Caution and fallback replicated. Templates missed long runs. Test flexible clocks on changing run lengths next. |
| [DIA-24 and DIA-25](docs/BALAH/DIA24_25.md) | Keep a fresh filter at transfer. Timing gained 244 on periodic tasks and lost 104 elsewhere. |
| [DIA-20 to DIA-23](docs/BALAH/MILESTONE3.md) | Learned preferences added 48 fan-out answers against neutral odds but lost 134 on reversal. Test unknown noise rates next. |
| [DIA-19](docs/BALAH/DIA19.md) | Matched second-action adaptation gained 24/2,560. Hold wiring repair. Separate transient noise from persistent changes next. |
| [DIA-09](docs/BALAH/DIA09.md) | Separating conflicts helped with two hidden mappings. The two-group limit failed to generalize to three. |
| [DIA-10](docs/BALAH/DIA10.md) | A beam over group counts solved 76/96 three-rule lessons versus 56/96 with a fixed pair. |
| [DIA-11](docs/BALAH/DIA11.md) | Keep singleton votes. Suppression lost two rare solves out of 18 and showed no common-task advantage. |
| [DIA-12](docs/BALAH/DIA12.md) | Choosing examples improved first guesses on recurring rules, 720/1,024 versus 616/1,024. Hold the change. The first interval included zero. Rare returns scored 69/512 versus 71/512. |
| [DIA-13](docs/BALAH/DIA13.md) | All replies scored 318/1,024 on rare returns versus 235 with hit-only conditioning and 166 for DIA-12. Both rare blocks passed. Independent rules showed no benefit. |
| [DIA-14](docs/BALAH/DIA14_15.md) | Under shared search, negative replies raised rare solves from 194 to 297/1,024. Both fresh blocks passed. |
| [DIA-15](docs/BALAH/DIA14_15.md) | Hold the 20% filter. Late switches scored 245/1,024 versus 296 for last only. On early switches the filter led 257 to 207/512. |
| [DIA-18](docs/BALAH/DIA18.md) | Hold all three. Averaging gained 5 recurring answers but lost 34 after late changes against DIA-17. See the 144 paired endings. |
| [DIA-17](docs/BALAH/DIA17.md) | Hold. Learned active scored 1,448/3,456 versus 1,409 for DIA-16. Recurring rules lost 19/384. |
| [DIA-15B/C and DIA-16/B](docs/BALAH/DIA16.md) | Hold. The new combination scored 255/768 versus 206 for the filter and 247 for last-only on late switches, losing 29/384 versus the original selector on rare returns. |

**Phase I** [Janus 2 Unified B](docs/BALAH/JANUS_UNIFIED.md) scored 8,099/9,216 exact words on shifted permutation histories. Keep the symbolic, Meridian and hybrid results separate. See DIA-19 for the first causal intervention screens. Sealed confirmation remains open.

For a worked example, run the [offline viewer](notebooks/BALAH_ACTIVE.ipynb) on panel `rare` with seed `4340`. See the [registered design](docs/BALAH/DIA12_PLAN.md), [results](Experiment%20Result/BALAH/DIA12.json), [archive verifier](tools/verify_dia12.py) and [Palantiri feedback](research/BALAH/PALANTIRI_FEEDBACK.md).

The symbolic learner sees strings and replies. The researcher supplied a family of position permutations, a partition prior and a memory update. There is no neural transfer claim. [Janus](docs/BALAH/JANUS.md) and [Optimus-1](docs/BALAH/ARCHITECTURE_AND_MODELS.md) are separate lines. The [inherited Elendril work](README.md#inherited-elendril-history) remains available. Run lightweight CPU checks here. Cloud studies require the owner.
