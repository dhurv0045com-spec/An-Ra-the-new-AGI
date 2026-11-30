# Avendi V8-Y7 two-input owner run

## Why the run ended after about 30 minutes

The scheduler reached the end of available development work. It recorded **75/84 development dispositions** with zero worker errors and zero jobs deferred by the clock. Of those 75 dispositions, 48 completed, including 30 training jobs, and 27 were gated. The gated jobs were all 18 preservation forks and nine unified arms. Kaggle detected neither historical ZIP. All nine pending jobs depended on those files, and the global confirmation lock never opened.

The longer session setting gives the scheduler time to finish eligible work. Extra time in this session would have left the same nine jobs pending. Recorded worker durations total 1,556 seconds across the lanes and exclude other notebook overhead. [Per-job metrics and archive identity](METRICS.json)

## Development findings

| Investigation | Results for seeds 7, 19, 41 | Interpretation |
|---|---|---|
| X1 structured traversal | Crossed exposure scored **320/320** complete families per seed with depth supplied, plus **128/128** at depths 9 and 12 combined per seed. The matched diagonal-exposure control scored **320, 308, 305 / 320** and **128, 112, 113 / 128** on the stress panel. | The present transition model traverses these supplied graphs. Crossing exposure helps two seeds and a ceiling ties the third. The aliased control uses the Y7 transition objective and therefore does not isolate the entire historical Y6 failure. |
| X2 stopping | The engineered stopping rule scored **320/320** per seed. The learned evidence head scored **0/320** per seed and falsely abstained on 99.7–100% of answer-required cases. | Use the engineered rule as the reference when diagnosing other components. A perfect score for that rule supports the supplied public evidence interface. The learned head remains unresolved. |
| X3 memory | The normal and nominal oracle-memory variants both scored zero on remembered families requiring an answer. | The nominal oracle writes existing live rows and leaves the learned stopping head in place. This weak control cannot isolate memory failure. Cross actual reference memory with engineered stopping next. |
| X4 paid information | Mean regret **.0193, .0087, .0087** on 20 cost–reliability cells per seed. All three passed the development gate. | The finite decision policy is a candidate for confirmation. These scores concern the three-state observation task. |
| R1 reader | All nine arms scored **0/96** complete families even on familiar development. Procedural readers extracted **761, 760, 739 / 768** queries, yet recovered only **3, 0, 1 / 768** complete graphs. Valid demonstrations also scored zero complete families. | Query extraction can succeed while recovering the graph fails. Diagnose role assignment and row association before allocating further one-shot training. |
| D1 state reset | Four cases per seed. Correct-state and wrong-donor suffix controls succeeded and self-reinsertion matched. There were zero failed free runs eligible for rescue. | State injection behaved as intended on the pilot. The rescue effect remains unmeasured. |
| D2 graph-suffix twins | Per seed, the oracle parse gave **4/4** correct twin pairs and **4/4** distractor invariance. The learned parse gave **0/4** for both. | The combined 50% score conceals a clean parse-dependent split on this tiny panel. Scale the diagnostic to its registered depth and pair counts before broader claims. |
| F and U | All preservation and unified arms were gated. | No new estimate of forgetting or integrated performance. |

The X1 premature-stop field reports 1.0 even in transition-only mode. It is a scorer issue in this mode. Use X2 to interpret stopping. X1's exact structured endpoint scores were reconstructed separately.

## Evidence and continuation

Verified all **1,126 manifest-listed entries** against their recorded SHA-256 and size, all 75 receipt source/protocol identities, and the final checkpoint manifest hashes for 30 trained jobs. Reconstructed endpoint and exact-graph family counts from archived rows. This audit used recorded predictions and did not execute model inference.

To continue **this exact run**, use the same Y4/Y5 notebook pin and this archive as its resume input. Its sealed design requires the two original archives. To improve the experiment, first rerun the cheap oracle-reader and engineered-stopping substitutions, and correct the nominal oracle-memory control to supply the actual relevant edge. Preserve the promising executor and paid-information checkpoints. Treat a changed experimental protocol as a new run with fresh confirmation.
