# Xavier Desk | Discovering and reusing tools

## Working scope

This release learns sequences of tools for a column of text in a local CSV. It inspects the installed Apache Arrow function registry and compatible WebAssembly modules in Toolbox at preview time. A new module can be added without editing the planner's vocabulary or retraining its network. The interface is intentionally narrow. Xavier cannot discover arbitrary desktop programs, operate unrestricted applications or guarantee retention on every future task.

Open **Start Xavier.pyw → Discover → Load demo → Discover and preview**. Read the examples in the preview, then click **Review** to approve creation of a new directory under Reports/Learned. The example teaches a sequence that trims whitespace, converts text to lowercase and replaces spaces with hyphens. The earlier planner then reads the transformed CSV and creates a file inventory and a ZIP. [Example outputs](Discovery-example.zip) include a verified CSV and an action trace.

For your own CSV, choose a column. Type a plain-language change or supply two to five input and output pairs. Explicit pairs take priority. Include edge cases such as leading spaces, numbers and punctuation. The normal desktop limit is 2 MB, 2,000 data rows and 100 columns. Selected values must fit 1,024 UTF-8 bytes. Training examples must fit 256 bytes each. All spreadsheet-like formula prefixes in the exported CSV are escaped, even outside the selected column. Use trusted local files. Review examples carefully because different rules can agree on the examples but disagree elsewhere.

## How it works

1. Xavier checks scalar functions for a compatible text interface. It probes candidate tools on synthetic strings and repeats in reverse batch order to check stability. This computer yielded 17 eligible Arrow tools. One additional operation failed a Unicode probe. Five demonstration plugins bring the total to 22.
2. In example mode the planner observes candidate results directly. It can compose up to five steps. The neural ranker receives comparison features derived from the observed and desired strings. It has no plugin identifier input. A second search uses character distance. If the searches both find solutions but disagree on a selected value, the app requests another example. Enter the original examples and add the requested value. A wider search is available when both searches fail.
3. In language mode the local Qwen model selects names from the discovered catalog. The software accepts a short array of registered tool names, never free-form code. It checks candidate simplifications against the proposed transformation. The language interpretation can be wrong or unsupported. In a small development check, five of six supported requests produced the expected sequence. The underscore replacement request needed examples. The test also rejected a translation request. This is separate from the example-driven benchmark.
4. The preview shows actual proposed changes. One approval authorizes the displayed output and optional follow-up. Xavier checks the source and tool versions again, recomputes results, reopens the exported CSV, and runs any requested follow-up on that copy. Verification establishes execution and data integrity. It cannot prove that the intended interpretation was correct.
5. The app stores up to 128 approved sequences in Reports/Skills. A record contains ordered handles and fingerprints of versions and probe behavior. It does not store source rows or user examples. At capacity it preserves existing records and reports that new learning was not saved. An updated tool invalidates reuse of the old sequence. Old weights remain frozen. The new ranker is a separate component of the existing workflow.

## Training and comparisons

Local GPU training used an NVIDIA GeForce RTX 4050 Laptop GPU, seeds 31, 47 and 83 and 17,512 synthetic preference pairs generated from eight existing Arrow operations. Seed 31 ships in tool_rank.pt. Validation used 2,738 pairs. The three runs ranked a demonstrated next step above an alternative in 88.97%, 89.30% and 89.15% of cases. Alternative steps can also solve a task. Pairwise ranking accuracy is not end-to-end success.

After training I built two packs of six randomly named WebAssembly functions each. In these tests the agent received synthetic example strings and outputs without a mapping from names to behavior. The functions were new combinations of character substitutions and removals. Tasks combined them with operations such as whitespace trimming, reversing and changing case. Correct means every separate test value matched the reference transformation.

| Search | Development set, 90 tasks | Second plugin set, 60 tasks |
|---|---:|---:|
| Fixed order, no scoring | 0 | Not run |
| Neural ranking alone | 55 | 44 |
| Character distance alone | 90 | 53 |
| Mixed search beam | Not run | 51 |

Character distance was the stronger standalone method. The shipped policy uses the neural ranking as a competing proposal to expose ambiguity. A follow-up test reused the second set's task definitions, used some values to detect disagreement, then checked ten other values per task. **49 of 60** were solved without a follow-up answer. One automatic result was wrong, nine tasks requested more evidence and one remained unresolved. A simulated teacher supplied up to two extra answers, resulting in **56 correct, three wrong and one unresolved**. These totals come from different scoring inputs than the standalone comparison and do not establish a general advantage for the neural component.

## Retention and regression

Six original skill records remained unchanged when the test library grew to 58 records. Reuse was checked after reloading from disk. The benchmark saved only sequences that had passed its reference check. In the app, the user decides whether to approve a proposed sequence. A separate four-process test teaches three skills and checks reuse of the first in a fresh worker. Previously trained components were preserved. The earlier task suite again completed 240/240 related runs over 120 combinations of seven existing outputs. The old test suite does not measure open-ended transfer.

The 27 earlier tests and eight new checks passed. The latter cover repeated use, stale data, a changed plugin, invalid modules, an infinite loop, memory capacity, conflicts and unsatisfiable goals. The isolated desktop test covers cancellation and an approved workflow with verified outputs. Live microphone use remains untested.

## Adding a tool

Place a compatible, trusted .wasm file in the app's Toolbox folder. Use a short alphanumeric name with optional underscores or hyphens. The next preview discovers it. The folder accepts 24 modules up to 64 KiB apiece. Each must export memory and a transform function accepting a 32-bit input byte count and returning the output byte count. Input starts at byte 0, output at 2048. Strings are UTF-8, each at most 1,024 bytes. No imports are supplied. Each value gets a fresh instance with a one-page memory limit and 100,000 units of execution fuel. The file format and runtime limits reduce exposure but do not guarantee that untrusted modules are safe. See make_tools.py for the bundled examples.

## Reproduce

Use the configured CUDA Python specified by the local cache's python.txt. The new dependencies are PyArrow 25.0.1 and Wasmtime 51.0.0. On this computer the latter is in ~/.cache/xavier-desk/discovery. The download excludes local environments, chat weights, saved skills, personal notes and Reports. Setup of the original language model is described in README.md.

Run the following scripts in a separate copy. Training rewrites generated weights and evaluations rewrite their measurement files.

- train_discovery.py fits the ranking network. make_tools.py rebuilds the five demo modules.
- evaluate_discovery.py, transfer_discovery.py and check_disagreement.py reproduce the three comparisons.
- verify_discovery.py and verify_restart.py check the new tools and memory in the CUDA environment.
- Run the desktop checks with Python 3.14 using `py -3.14 -B -m unittest -q` and `py -3.14 -B verify_desktop.py`.
- validate_joint.py and stress_joint.py exercise the earlier GPU planner.

Raw [training metrics](discovery_training.json), [development trials](discovery_results.json), [transfer trials](discovery_transfer.json), [clarification results](discovery_recheck.json), [restart check](discovery_restart.json) and [earlier planner regression](discovery_regression.json) are included.
