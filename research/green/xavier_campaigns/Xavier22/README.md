# Xavier 22 | Evidence inside the transformer

[Offline notebook](../../../../notebooks/XAVIER22_MATCHED_20M_50M_OFFLINE.ipynb) · [Pilot results](../../../../Experiment%20Result/Xavier22/README.md) · [Plan](PLAN.md)

## Run and recover

Upload the notebook to Kaggle and select two T4 GPUs. Leave MODE set to full. Run all cells offline and download **XAVIER22_FULL_MODELS.zip**. The smaller **X22_full/XAVIER22_RESULTS.zip** carries the case receipts and comparisons. Check the final cell and STATUS.json for consolidation before treating the export as complete. The model ZIP contains the results ZIP, curated weight inventory, runtime, patch loaders and demo. Budget approximately 8–11 hours on two T4s and allow 8 GB for artifacts and temporary files. This is an estimate from prior throughput. A single GPU runs the same workload sequentially. No timing cutoff reduces the larger model's training.

Use smoke for an execution test and pilot for a short learning test. Full includes seeds 2003, 2011 and 2017 at each size plus an X21 control at each size on 2003. Each path receives the same 80,000 successful updates at batch 48. Byte-level input, label and domain hashes must match at 23,000, 34,500, 57,500, 69,000 and 80,000 updates. The control uses X21 training under the same new validation protocol. The matched comparison is the last checkpoint. The selected and repaired variants have separate receipts.

On interruption keep the whole X22_full directory with plan.json, job folders and resume.pt. Set RESUME to its mounted path in a clean session running the same notebook and PyTorch build on the same GPU type. Checkpoints include model, optimizer, RNG, trace, counters and input hash. They are written at milestones and approximately every 480 training seconds. Recovery before the first save requires restarting the job. Finished jobs remove the resumable checkpoint after cold verification. Standalone weights cannot resume optimization exactly. If only packaging failed, keep the working directory and rerun the export cell.

After extracting the model archive, use Python with NumPy and PyTorch. The demonstration runs on CPU by default.

~~~sh
python predict.py
python predict.py --size 50 "start 3 add double reflect"
~~~

The vocabulary is start, an integer from 0 to 15, then 1–16 operations chosen from add, subtract, double and reflect. Operations act modulo 16. The demo prints all three model paths. It is a structured command executor with no desktop permissions.

## What is learned and what is supplied

- The causal transformer retains X21's relation features, belief bank, demonstration encoder and stop head. A learned input projection now inserts an extra 16-value vector into its query. For graph, command and tool tasks this vector comes from the task-specific X21 modules. For logic it estimates binary relations from the observed contingency tables. For strings it pools conditional character distributions. For shift and native it matches input and output coordinates using agreement and iterative normalization. The evidence code supplies strong priors. The transformer learns to interpret those features. In supervised training the new vector is withheld independently from approximately 25% of examples. Native posterior-distillation batches retain the evidence.
- **standard** uses the explicit X21 output routes for graph, commands and tools. **backbone** uses the transformer answer with the extra evidence. **plain** suppresses that evidence and the output overrides. It retains older X20 features and the public depth encoding. The backbone column is a different intervention from the X21 backbone column. Use plain for the closest comparison. These are inference ablations rather than independently trained controls.
- The last eligible checkpoint is preferred unless the saved earlier one wins on all three disjoint validation panels, exceeds mean utility by .005, and loses at most .01 per skill group and .04 per individual task. The same test governs choosing the larger protected checkpoint. It cannot ensure improvement on test data.
- Calibration selects a confidence threshold per task from a fixed grid using a Wilson lower bound on disjoint data. A threshold above one means abstain on all cases. Report coverage and errors under distribution shifts. This is a diagnostic with no statistical guarantee after grid selection.
- Additional CPU policy training derives 16 subgoals from each existing tool demonstration in up to 256 training batches. It updates only the action decoder. Pilot uses 1,200 updates of 256 samples. Full uses 2,400. Both model sizes and both recipes get the same repair budget. Adopt only if three-action validation improves and no depth loses more than one point. The patch targets last.pt. Each job keeps the parent, candidate, adoption decision, separate depth tests and retested.json with the ten-domain results. No additional backbone training is counted here.
- Without the extra evidence, optional ridge readouts train on frozen hidden states from up to 48 already-seen batches per domain and phase. A task must improve on three validation streams. The fallback loader uses separate weights and suppresses confidence for changed answers. Its results never enter the main accuracy.
- The DIA-86 extension shares a learned update across a graph of observed transitions. Teacher supervision trains local messages. At inference it performs 28 recurrent passes. It is a separate planning experiment. The original feedforward student, explicit planner, frozen evidence, Janus comparisons and controlled file tests remain in the notebook.

## Reproduce and inspect

Use the repository checkout containing the X21 builder, the pinned X19 offline notebook and BALAH Git object 15441f4ea3025f6425f9f09ef4527771c81ff726. These are build inputs only. The exported notebook is self-contained.

~~~sh
python -B build.py
python -B verify.py /path/to/output smoke
python -B tests.py /path/to/output/x22_runtime_HASH
python -B restart.py /path/to/output/x22_runtime_HASH
python -B audit.py /path/to/XAVIER22_SMOKE_MODELS.zip
~~~

Substitute the extracted runtime directory for x22_runtime_HASH. For a full run audit the FULL archive. SUMMARY.json reports pre-repair comparisons. extra-SEED-RECIPE.json contains the independent cases, second test stream and selective-risk diagnostics. Consult policy.json, retested.json and fallback.json inside each model folder for the separate interventions. Numeric Gauntlet gates measure engineering integrity. No sealed cognitive ranking is implied.
