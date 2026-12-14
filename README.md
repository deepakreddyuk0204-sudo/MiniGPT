# MiniGPT

MiniGPT runs on this Mac. Double-click `~/Applications/MiniGPT.app` to open chat in Safari, even if another browser is your default. The [direct link](http://127.0.0.1:8501/) opens in the browser handling the link. You can close the browser, Terminal and Codex. The service stays available while you are signed in and the Mac is awake.

## Chat and model choices

| Choose in the composer | What runs locally |
| --- | --- |
| Gemma 4 | Default general chat. Uses the existing `gemma4:latest` model through Ollama. |
| Qwen3 8B | Independent general chat with a verified 5.03 GB quantized model and llama.cpp on Metal. [Weights and licence](docs/LOCAL_CHAT.md#model-provenance) |
| MiniGPT | The small PyTorch model trained here. It continues a passage and often produces incoherent text. |

The new interface uses HTML, CSS and JavaScript served by Python on the loopback address. It streams answers and supports model switching, stop, retry, copy, search and deleting individual chats. The browser stores conversations locally in its site data. Use the same browser profile and address to see them again. Clearing site data or using a private window can discard them. Avoid entering secrets. The model has no file, search or shell tools.

For general chat, MiniGPT supplies up to 12 recent completed exchanges plus your new prompt. The models have an 8,192-token context budget with up to 1,024 tokens for a reply. Earlier messages may fall outside that budget. Both models can give wrong answers. Model weights load on demand and are set to unload after about two minutes idle, so the first message after a break may take longer.

## Automatic startup and recovery

The installed service starts in the background **when you sign in after a restart**. It does not open a browser at login. macOS supervises it with the per-user LaunchAgent `local.minigpt.assistant`. Repeated crashes can delay restarts. If a reply is interrupted, use **Retry reply** when the connection returns. The app avoids resending a partial answer automatically.

If Ollama is closed, MiniGPT can start a private local Ollama process. If Gemma fails before sending text, the app can switch to local Qwen3 and displays a notice. The Qwen runtime and educational checkpoint are copied into `~/Library/Application Support/MiniGPT` at installation when available. Moving the source directory afterwards leaves the service intact. Gemma still uses the Mac's Ollama installation and model library.

To check the installed service from the project directory, run

```sh
.venv/bin/python scripts/install_mac.py status
```

To repair just the Safari shortcut, run `.venv/bin/python scripts/install_mac.py shortcut`. This leaves the running service and your chat history alone.

If it stays offline, check that the background item is allowed in macOS System Settings under **General → Login Items & Extensions**. Check that port 8501 is free of other applications. To reinstall or upgrade, run `.venv/bin/python scripts/install_mac.py install`. To stop the service and remove automatic startup and the app shortcut, use `.venv/bin/python scripts/install_mac.py uninstall`. This keeps the local runtime, models and browser history.

### Install on another Apple silicon Mac

First follow the [Python setup](#reproduce-from-a-fresh-checkout) below. Complete the training steps before installing if you want the text playground. For general chat, prepare Gemma, Qwen or both. Only run the download commands for models you want. The installer uses `uv` and may need internet access during setup.

```sh
# Gemma needs an existing Ollama installation. Skip if already downloaded.
ollama pull gemma4

# Independent Qwen backup
.venv/bin/python scripts/setup_llama.py
.venv/bin/python scripts/download_chat_model.py

# Register the per-user service and check it
.venv/bin/python scripts/install_mac.py install
.venv/bin/python scripts/install_mac.py status
```

For a temporary development session, use `.venv/bin/python scripts/serve.py --port 8502` and open [the development server](http://127.0.0.1:8502/). Stop it with Control-C. The older [Streamlit launcher](docs/LOCAL_CHAT.md) recognises the running service on port 8501 and prints its address.

### What was verified locally

The M4 Pro rebuild passed 88 automated tests. After a forced service exit with Qwen loaded, macOS started a new process and the health endpoint responded in 0.20 seconds in that run. The previous Qwen worker exited. Qwen then answered 6 × 9 with 54 and Gemma answered 37 + 28 with 65. A separate browser test confirmed that a follow-up recalled a detail after reloading. The login configuration was unloaded and loaded again without rebooting the Mac. These checks measure individual recoveries. Model loading and answer generation take additional time.

## The from-scratch model

A 1,298,880-parameter decoder-only language model you can train, inspect and run on a Mac. It starts with random weights and learns to predict the next UTF-8 byte from ten chapters of Lewis Carroll’s *Alice’s Adventures in Wonderland*. The other two chapters are held out. PyTorch provides tensors, automatic differentiation and AdamW. The repository implements the decoder, attention mask, layer normalization, byte tokenizer, data sampler and generation loop.

The recorded run reached **6.94 test perplexity per byte** in **600 updates** on an M4 Pro. Given the prompt `Alice `, its output began `sould coull thid drepthe on hared`. Use it to study how next-token learning works. Its samples are frequently incoherent. [Model card and results](docs/MODEL_CARD.md) · [Architecture diagram and learning notes](docs/LEARNING.md) · [Data and rights](docs/DATA.md)

## Use the trained model on this Mac

The local checkout includes a trained checkpoint in `runs/alice/last.pt`. In the new app, choose **MiniGPT · Text playground** in the composer. For command-line generation or the original Streamlit interface, run

```sh
source .venv/bin/activate
python -m minigpt.generate --prompt "Alice " --tokens 120 --temperature 0.8 --top-k 20 --seed 42
streamlit run app.py --server.address 127.0.0.1 --server.port 8502 --browser.gatherUsageStats false
```

Open the local address Streamlit prints and select **MiniGPT playground** in the sidebar. The playground remembers submitted passages for display. Each prompt starts a fresh continuation with the most recent 128 bytes as context. The app runs inference on CPU. Set `MINIGPT_CHECKPOINT` to point it at another local run.

## Reproduce from a fresh checkout

Run the following commands inside the repository. The tested environment uses native arm64 Python 3.12.14 on macOS. The exact Python version is in `.python-version`. The committed `uv.lock` records package versions and distribution hashes. The initial setup downloads the interpreter if needed and installs dependencies into `.venv`. Corpus preparation needs network access once. All subsequent training and generation are local.

With an existing `uv` installation, start at `uv sync --frozen`. Alternatively, use an existing Python 3 with venv support to install the tested uv version in this checkout:

```sh
python3 -m venv .tools
.tools/bin/python -m pip install uv==0.13.9
export PATH="$PWD/.tools/bin:$PATH"
uv sync --frozen
source .venv/bin/activate
```

1. Check the environment. The audit prints RAM, available storage, Python, PyTorch and the actual gradients from a CPU probe and an MPS probe when available.

   ```sh
   python scripts/audit.py
   ```

2. Verify and prepare the book. Run the offline unit and interface tests.

   ```sh
   python -m minigpt.data
   python -m pytest -q
   ```

3. Run the tiny checkpoint smoke test and single-batch memorization test. Both use verified training text.

   ```sh
   python -m minigpt.diagnostics
   ```

4. Train the default experiment. The command first measures four disposable optimizer steps with the same model and batch shape. After a passing probe it reseeds, constructs fresh weights and starts the bounded run.

   ```sh
   python -m minigpt.train fit --out runs/alice --steps 600 --seconds 600
   ```

5. Evaluate the frozen checkpoint and sample a continuation. Evaluation writes all split scores, a training-derived frequency baseline, checkpoint SHA-256 and two unedited seeded samples to `runs/evaluation.json`.

   ```sh
   python -m minigpt.evaluate --checkpoint runs/alice/last.pt
   python -m minigpt.generate --prompt "The Rabbit " --tokens 120 --seed 42
   streamlit run app.py --server.address 127.0.0.1 --server.port 8502 --browser.gatherUsageStats false
   ```

A fresh clone recreates the weights through training. The repository tracks small measured reports in `results/`. Downloaded chapters, the local environment and binary checkpoints are Git-ignored. If resuming work in this checkout, use a fresh output name for a new experiment. `fit` protects existing checkpoints.

The original clean-clone checks covered the smoke test, fixed-batch test, short train/resume rehearsal, evaluation and generation. On CPU, four uninterrupted updates matched the weights and final losses from two updates followed by two resumed updates. The new MPS run reached 600 steps in 17.25 seconds including preflight and measured train, validation and test losses of 1.8868, 1.8923 and 1.9376. Timings in the committed reports below describe the original run.

## Control an experiment

For a quick rehearsal, use a separate run and deliberately stop after two steps. The second command restores the model, optimizer, original hyperparameters, corpus identity and random-number states, then continues to four total steps.

```sh
python -m minigpt.train fit --out runs/rehearsal --device cpu --width 32 --layers 1 --heads 2 --context 32 --batch-size 2 --steps 2 --seconds 60
python -m minigpt.train resume --out runs/rehearsal --device cpu --steps 4 --seconds 60
```

Use `python -m minigpt.train fit --help` for width, depth, heads, context, dropout, batch size, seed and learning rate. Width must divide evenly across heads. Training selects MPS on supported Macs and otherwise selects CPU. Resume on the original device. Generation supports a temperature of zero for greedy decoding, top-k from 1 to 256, and deterministic draws with a given seed on the same stack. A longer prompt is accepted and the context window advances after every generated byte.

Each run directory contains:

| File | How to use it |
| --- | --- |
| `preflight.json` | Inspect timed full-size steps, process RSS and Metal allocations before training. |
| `last.pt` | Resume or generate from this atomic checkpoint. The trainer saves every 100 steps and at a normal stopping boundary. |
| `history.json` | See pre-training validation and subsequent validation scores. Each logged training loss belongs to the last batch before its update. |
| `run.json` | Read the seed, model dimensions, completed updates, targets seen, actual times and stopping reason. |

The wall budget is checked between updates. Setup, preflight and finishing an in-flight update or checkpoint add elapsed time. Force-quitting can discard updates since the latest checkpoint. Replaying on a different PyTorch version or processor can change numerical results. [Reproducibility details](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## Size, runtime and cost

The audited host has 24 GiB of unified memory, a 14-core CPU and a 20-core M4 Pro GPU. The active system Python was 3.15.2. This project uses an isolated 3.12.14 environment with PyTorch 2.15.0. The original storage audit showed 768 GiB available. The local environment used about 1 GiB and the training checkpoint about 15 MiB. Allow extra disk space for installation caches. [Environment audit](results/environment.json)

With batch size 8 and context 128, four preflight updates reached a maximum **sampled Metal driver allocation of 128.75 MiB** and a **process peak RSS of 442.77 MiB**. Those counters can overlap on Apple silicon. Warm median time was about 12.7 ms per update. The recorded training session took 8.51 seconds including preflight, and final evaluation plus sample generation took another 1.48 seconds. These measurements apply to this machine and configuration. [Memory samples](results/alice/preflight.json) · [Run record](results/alice/run.json)

The probe requires more than 512 MiB system memory available and a sampled Metal driver allocation below 75% of the recommended GPU working set. A sample between updates can miss transient GPU peaks. Increasing context increases attention matrix size quadratically. Start with a smaller batch or context if a probe fails. Other apps share the same memory, and longer runs consume local power and can heat the laptop. This workflow uses no paid API or cloud compute.

## Read the code

| Module | Start here to understand |
| --- | --- |
| [tokenizer.py](minigpt/tokenizer.py), [data.py](minigpt/data.py) | UTF-8 IDs, source verification, chapter splits, shifted targets and mini-batches |
| [model.py](minigpt/model.py) | Shapes, embeddings, causal heads, residual streams, MLP, normalization and loss |
| [engine.py](minigpt/engine.py) | Gradient updates, clipping, token-weighted evaluation, checkpoint state and resumption |
| [train.py](minigpt/train.py), [diagnostics.py](minigpt/diagnostics.py) | Budgets, logs, memory checks and the fixed-batch experiment |
| [evaluate.py](minigpt/evaluate.py) | Full-split scores, frequency baseline and recorded sample settings |
| [generation.py](minigpt/generation.py), [generate.py](minigpt/generate.py) | Temperature, top-k, context cropping and the text CLI |
| [serve.py](scripts/serve.py), [web/](minigpt/web/) | Local HTTP server, model selection, streaming and browser history |
| [ollama_chat.py](minigpt/ollama_chat.py), [qwen_runtime.py](minigpt/qwen_runtime.py) | On-demand inference, model recovery and process ownership |
| [install_mac.py](scripts/install_mac.py) | Isolated installation, launchd login job and rollback |
| [app.py](app.py), [tests/](tests/) | Original Streamlit interface and executable checks |

## Project provenance

Codex generated the implementation, tests and documentation for this independent learning project, including the Mac rebuild. The measurements come from executing the code on the local Mac. The small educational decoder started with random weights. The chat models use existing weights from Google and Qwen. The Gemma installation tested here reported Ollama digest `c6eb396dbd5992bbe3f5cdb947e8bbc0ee413d7c17e2beaae69f5d569cf982eb`. The `latest` tag can change with a future pull. No model weights are distributed in this repository.
