# Six-model follow-up | 27 December 2026

[Published campaign](KAGGLE_20M_SCIENTIFIC_REPORT.md) · [GPU measurements](CAUSAL_AUDIT.json) · [Runtime table](KAGGLE_20M_CROSS_RUNTIME.md)

## What the published scores support

Xavier 12 is the first candidate for retention work. It got 16/16 counterfactual groups and 50% on C, yet its A accuracy fell from 13/32 to 7/32. Xavier 10 finished in 283 seconds versus 1,763 and retained 9/32 on A. Their depth-12 scores were 25% and 0%. The tiny samples make ranking uncertain. Neither demonstrated reliable deep composition. Table-wide failures in modularity and confidence diagnostics warrant independent measurements before treating those scores as causes. The six arms did not include Xavier 13. Its public hybrid score is a separate experiment.

## New causal audit

On the RTX 4050, seed 2026, change the second half of two length-16 sequences and measure the largest absolute change in earlier logits. Compare fresh models before and after the fixes. Backpropagate synthetic next-byte cross entropy on two length-32 inputs and count elements of tensors receiving a gradient. Connectivity does not measure useful learning. These are architecture checks, not rescoring trained Kaggle weights.

| Arm | Original change | Fixed | Connected / registered |
|---|---:|---:|---:|
| Iron | 1.70467 | 0 | 20,204,171 / 20,204,171 |
| C++ mirror | 0.01253 | 0 | 20,204,165 / 20,204,165 |
| Xavier 10 | 0 | 0 | 20,199,114 / 20,199,114 |
| Xavier 12 | 0 | 0 | 20,185,860 / 20,185,860 |
| Briareus | 0.43601 | 0 | 4,579,328 / 20,168,654 |
| Transformer | 0.36159 | 0 | 20,498,184 / 20,528,013 |

All six retained sensitivity to the changed suffix. A second test perturbed a length-seven sequence with early stopping enabled where available. The original Iron final-token and C++ whole-sequence stopping probabilities affected earlier positions. Each prefix now has its own stopping weights in the training factory. Briareus required left-only convolutions as well as causal attention. Its byte bridge bypasses most of the full core. Treat it as a smaller active encoder until the bridge is redesigned.

The worker now checks causality before training, records connected size, supplies the module to the causal audit and uses math attention for derivative probes. Tied winners receive no credit in the frontier and continual evaluations. Compare against a rerun of every arm because this changes scoring. Run python -m research.green.ivil_capacity_audit audit.json on CUDA to repeat the architecture check.

## Programming language and the next experiment

The training factory used PyTorch for both native mirrors. Rust Iron and C++ differ in architecture and halting. Both reached 43.8% on C. Published batch-one medians across three timing repeats were 0.0109 ms for Rust, 0.0183 ms for C++ and 0.1337 ms for Xavier 10 on Python CUDA. These are distinct implementations and workloads. Their ratios cannot isolate a language effect. The small original parity probes agreed within 0.000001. Legacy native readers still use sequence-level halting. New exports are flagged as unverified for those readers. Keep corrected scoring in PyTorch until both native implementations pass prefix and trained-weight parity.

1. Rerun the causal comparison first. Keep raw outcomes and report ties. Then use at least three matched seeds, with the same episodes and update counts. Compare the 20M Xavier 10 and 12 arms to Xavier 13 byte-only and hybrid separately on unseen templates. Include novel symbols, graph edits, misleading evidence and depths above 12.
2. Test fixed-budget replay on Xavier 12 against no replay and equal-compute fresh examples. Measure A and B after every stage, gain on C, worst old-task loss, memory bytes and wrong confident answers. Require improved retention without reduced new learning on independent seeds.
3. Isolate runtime effects by porting one identical architecture and trained checkpoint across all three languages. Match CPU hardware, precision, thread count, inputs, warmup and timing boundaries. Check per-token logits and decisions before timing. Report GPU numbers separately. Independent confirmation remains open.
