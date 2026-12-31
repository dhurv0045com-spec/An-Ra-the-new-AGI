# Xavier Desk | Local research pilot

Open **Start Xavier.pyw** on Windows with Python 3.11 or newer and Tk installed. If Windows opens an editor, run `py -3.14 -B XavierDesk.py` from this folder. The local language model is configured on this computer. After setup, the app works offline. The simulations, archive review and file tools require only the Python standard library.

## Learn a new tool sequence

Open **Discover**, select **Load demo**, then **Discover and preview**. Check the suggested changes, then choose **Review**. Xavier learns a product-name transformation from example pairs and uses the resulting CSV as input to the inventory and ZIP tools. For other tasks, choose a local CSV, select a column and describe a change or enter before and after examples. Results appear under Reports/Learned.

Read [the tool discovery study](Discovery-study.md) for training, test results, limits and the interface for new WebAssembly tools. The Discovery feature uses the existing local CUDA worker with PyArrow 25.0.1 and Wasmtime 51.0.0. Both are set up on this PC. On another computer install those packages in the configured CUDA environment as well as the chat dependencies below.

## Plan a multi-step task

Choose **Folder**, type **Find duplicates and make an inventory and create a ZIP**, then choose **Plan**. Check the proposed outputs, then click **Review** to authorize the full task. After it finishes, use **Open reports** and look in **Plans**. Try **Chat What was verified in my last plan?**

The Plan feature requires the configured GPU conversation environment. It supports seven output types. All file outputs use the original eligible source files. The planner chooses the order, so a request for unique copies and a ZIP will still archive every eligible original. It cannot chain one output into another. Some combined folder requests also trigger planning through Send. Use Plan explicitly for reliable routing.

Read [the shared learner study](Joint-study.md) for the training setup, supported goals, tests, reproducibility and remaining failures.

## Start here

- **Conversation**. Type an everyday question or start with **Chat** to bypass action routing. The first reply may take 20–30 seconds while the model loads. Follow-up questions use the last three exchanges. **Clear chat** resets them. Conversation stays local and generated text has no tool access.
- **Personal memory**. Type **Remember that my robot is named Pip** and review the prompt. **What do you remember?** lists saved notes. **Forget note 1** asks before removing that entry. Up to eight notes of 140 characters each live in Reports/Notes as plain text. They are included in local chat and survive closing the app and clearing conversation. Avoid private credentials.
- **Motion Lab**. Select the button and try **Reach 9**, **History**, **Random world**, **Learn this world**, **Revisit a saved world**, then **Reach 2**. **Exit motion** returns to research. The app sees action outcomes, explores on request and saves movement maps in Reports/Motion. The 64-map library keeps partial maps. Revisit uses a complete saved map in a new simulation.
- **Folder**. Pick a trusted local folder and try **Find duplicate files**, **Make an inventory** or **Organize copies by type**. **Review** asks before writing a new directory in Reports/Tasks. Open reports to view it. Each operation targets all eligible files at the top level, with no recursive traversal. The duplicate check compares SHA-256 hashes. Organized copies include all eligible files, including duplicates. Your originals remain in place. Folder reports record source paths and filenames.
- The folder limit is 500 files and 128 MiB for hashing or copying. Subfolders, hidden files, links and offline placeholders are skipped. Use a stable folder and avoid shared directories that are actively changing. A failed operation can leave partial copies. Preview again after changing the folder. Review is specific to folder operations. Asking the archive tool to write a report saves one directly.
- The original single-action controls remain available alongside the learned planner. A reply labeled Chat only does not perform an action. The language model can give inaccurate advice. Check the app's observed status or verified outputs.

Read [the movement study](Adaptive-study.md) for the GPU results and limits.

## Chat installation

The ZIP omits the language model, Python environment, local memory and Reports. On the original PC the app looks in ~/.cache/xavier-desk. Keep the existing CUDA Python environment at the path in python.txt. Chat uses a separate local process that releases GPU memory on exit. The archive review, file tools and simulators work without chat.

For another CUDA PC, prepare Python 3.11 with CUDA-enabled PyTorch (tested on 2.11.0+cu128) and Transformers 4.57.3. Put the absolute path to its python.exe in ~/.cache/xavier-desk/python.txt. Install the [Qwen2.5-1.5B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) under ~/.cache/xavier-desk/qwen with config.json, generation_config.json, tokenizer_config.json, tokenizer.json, LICENSE and model.safetensors. The weights file has SHA-256 dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee.

## Switch Lab

Select **Switch Lab**. The simulator has eleven switches A through K and a hidden repeating pattern. The starting target is K. Press **Step** three times, then **Why**. Ask **What if D?** for a prediction without a press. Select **Continue** to execute the plan. Enter **Change machine** and **Continue** to watch Xavier notice a wrong prediction and try again. Try **Goal F**, **History** or **Exit lab**. Returning to archive work restores your existing selection unless you chose a new ZIP or sample.

This is an interactive simulation with a small trained network. The predictor assumes equal input moves cause equal output changes. It can be confidently wrong when the wiring is random. See [the neural study](Neural-study.md) for tests, controls, training and limitations.

## Run the neural test on real data

Select **Sample study**, type **Test predictor** and then **Write a report**. Xavier runs seed 31 on the original evaluation prompts. The report keeps the new results separate from the archived runs. This command requires the matching X16 panel file. It uses CPU inference and does not retrain a model.

## Try a conversation

1. Select **Sample study**, then **Step**. Ask **Why?** to see the proposed reader and its estimate.
2. Enter **Preview only** and select **Continue**. No report is written. Reader statistics still update.
3. Ask **Which model is better?** and **What should I test next?**
4. Enter **Write a report**, then select **Open reports**. The report includes per-seed counts, metadata hashes and an action log.

**Step** performs one action. **Pause** holds the task between steps. **Continue** completes the remaining actions synchronously. It cannot be interrupted during a read. Opening another selection starts a new task. **Status** rechecks the file inventory. When an archive changes the program discards affected conclusions and keeps earlier reports on disk.

**Speak replies** uses Windows speech synthesis. **Dictate** starts one Windows recognition request after a click. Review the words before sending. A compatible speech language and microphone are required. The speech engine was exercised with silent output. Live audio and microphone input remain untested.

## What the app knows

This standalone pilot uses the local movement and light predictors and a separate pretrained conversation model. The original Xavier backbone is unchanged. It reads selected JSON entries directly without extracting or running archive code. Use trusted experiment archives. Checksum comparisons apply to the entries read. They do not authenticate an archive. Directory change detection uses names, sizes and CRCs. Saved predictions are recounted against stored labels. This does not rerun model inference or establish that the labels are correct.

The bundled sample contains the rule study. Select ZIPs accepts up to four files with the same layout as the original X16 rule evidence, repair evidence or state manifest. Comparisons are within each archive across matched seed sets. A manifest supports job counts only. Each archive is expected to contain one study. The program uses the first successful compatible reader.

Local Reports/memory.json stores success and failure counts by filename layout and reader. It stores no file paths or speech. Reports include source basenames and evidence hashes. The temporary conversation disappears on exit. Approved personal notes and learned movement maps persist separately.

## What the experiment showed

Run `py -3.14 -B -m unittest -v test_desk` for the seven archive checks. Run `py -3.14 -B benchmark.py` with the three original X16 ZIPs in Downloads or pass their folder as the first argument. The large state and repair archives are excluded from this package.

Reader attempts required for all three archives combined, with the same saved scores and manifest status on every pass

| Selection method | Pass 1 | Pass 2 | Pass 3 |
|---|---:|---:|---:|
| Fixed reader order | 6 | 6 | 6 |
| Outcome counts with score preference | 6 | 5 | 3 |
| Filename rule | 3 | 3 | 3 |
| Shipped app, filenames then outcome ranking | 3 | 3 | 3 |

All passes reused the same three inputs. Attempt counts exclude inventory and report writing. Matching the filename rule shows no measured gain from learning here. The app estimates reader success with a smoothed frequency, gives priority to score evidence and avoids readers whose required file is absent. The estimate is uncalibrated. Recommendation text is rule-based.

The next research test should use previously unseen workspaces where filenames alone cannot settle which action will succeed. Measure recovery when an action fails, false completion claims and retained task accuracy. See the reference design for the larger conversational world model and proposed release criteria.
