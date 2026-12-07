# Kaggle pipeline

`kaggle_pipeline.ipynb` runs the whole model side of the project on a free Kaggle GPU:

1. QLoRA fine-tuning of Qwen2.5-3B-Instruct on `data/processed/train.jsonl` (assistant-only loss)
2. Merging the adapter and exporting a **Q4_K_M GGUF** (the same quantization as Ollama's `qwen2.5:3b`)
3. Serving the baseline (`qwen2.5:3b`) and the fine-tuned model (`sauda`) with Ollama
4. Offline and online evaluation of both, plus `reports/results.md` and figures

## Before you start

- A Kaggle account with **phone verification** (needed for GPU and Internet).
- A Gemini API key (simulated customer and judge in the online evaluation).
- Optional: a Hugging Face **write** token, only if you want to push the adapter to the Hub.
- The repo must contain `data/processed/{train,val,test}.jsonl` (built with `scripts/build_dataset.py`).

## Step by step

### 1. Get the repo onto Kaggle

Pick one:

- **Kaggle Dataset (works for private code):** make a zip of the repo **without** `.venv/` and
  `.env` (never upload your keys). From the repo root, after committing:

  ```powershell
  git archive --format=zip -o sauda.zip HEAD
  ```

  (`git archive` only includes committed files, so commit `data/processed/` first. Otherwise zip
  the folder by hand and leave out `.venv` and `.env`.)
  On Kaggle: **Datasets → New Dataset → upload `sauda.zip`**, keep it private. Kaggle unpacks it.
- **Git URL:** if the repo is on GitHub and public, set `REPO_SOURCE` in the config cell to the
  clone URL (for example `https://github.com/<user>/<repo>.git`).

### 2. Create the notebook

1. Kaggle → **Code → New Notebook**, then **File → Import Notebook** and upload
   `notebooks/kaggle_pipeline.ipynb`.
2. Right sidebar → **Session options**:
   - **Accelerator: GPU T4 x2** (or a single T4). The notebook uses one GPU either way.
     Do not pick P100: no fp16 tensor cores and it is not the setup this was planned for.
   - **Internet: On**.
3. **Add Input** → your repo dataset (skip if you use a git URL).
4. **Add-ons → Secrets**: add `GEMINI_API_KEY` (and `HF_TOKEN` if pushing to the Hub), and tick
   **Attach to notebook** for each.

### 3. Configure

Edit only the first code cell. The defaults run everything:

| Setting | Default | Notes |
|---|---|---|
| `REPO_SOURCE` | `"auto"` | Finds the repo under `/kaggle/input`; or a folder path, or a git URL |
| `RUN_TRAINING` / `RUN_EXPORT` / `RUN_EVAL` | `True` | Turn parts off to re-run only some steps |
| `N_EVAL_CONVERSATIONS` | `50` | Online conversations per model |
| `PUSH_TO_HUB`, `HF_REPO_ID` | `False`, `""` | Pushes the LoRA adapter as a private Hub repo |
| `ENV_OVERRIDES` | `{}` | Extra env vars for the eval scripts, e.g. `{"CUSTOMER_MODEL": "..."}`. Anything unset comes from the repo's `.env.example` |
| `MAX_SEQ_LEN` | `4096` | Longer conversations are dropped (the count is printed). Lower to 3072 on CUDA OOM |
| LoRA / training | r 16, alpha 32, 2 epochs, lr 2e-4 | See the config cell |

### 4. Run

- **Interactive:** **Run All** and keep the tab open. Good for a first run, because you can watch
  each section (the masking check, the loss curve, the tool-call sanity check).
- **Background:** **Save Version → Save & Run All (Commit)**. Runs without the browser open
  (12 hour limit) and keeps `/kaggle/working` as the version's output. Secrets still work.

Rough runtimes on a T4 (they depend mostly on dataset size and Gemini rate limits):

| Section | Time |
|---|---|
| Setup (installs) | 3–5 min |
| Training, ~500 conversations × 2 epochs | 1–2.5 h |
| Merge + GGUF export (includes building `llama-quantize`) | 10–15 min |
| Ollama install + model pull/create | 3–5 min |
| Evaluation, 2 models × (offline + 50 online conversations) | 1–2 h |

### 5. Download the results

From the notebook's **Output** panel (or the saved version's **Output** tab):

| File | What it is |
|---|---|
| `sauda_results.zip` | `reports/` (results.md, figures, per-run metrics and conversations) and `outputs/` (LoRA adapter, `training_curve.png`, `losses.json`, `run_config.json`, `Modelfile`, Ollama log). Merged weights and the GGUF are left out |
| `outputs/sauda-q4_k_m.gguf` | Fine-tuned model for Ollama (~2 GB) |
| `outputs/Modelfile` | Ollama Modelfile for that GGUF (same template and parameters as `qwen2.5:3b`) |

`outputs/sauda-merged/` (~6 GB fp16 safetensors) stays on Kaggle; download it only if you need it.
Copy `reports/` from the zip into the repo to keep the results with the code.

## Use the fine-tuned model locally (demo)

1. Put `sauda-q4_k_m.gguf` and `Modelfile` in the same folder (the Modelfile says
   `FROM ./sauda-q4_k_m.gguf`).
2. In that folder:

   ```powershell
   ollama create sauda -f Modelfile
   ollama run sauda "Hi, do you sell basmati rice?"
   ```

3. Point the agent at it in `.env`: `AGENT_MODEL=sauda` (keep `AGENT_BASE_URL=http://localhost:11434/v1`).

## Re-running only part of the pipeline

- **Only evaluation** with a GGUF from an earlier run: add that run's output (or a dataset with the
  GGUF) as an input, then set `RUN_TRAINING = False`, `RUN_EXPORT = False` and
  `GGUF_PATH = "/kaggle/input/<...>/sauda-q4_k_m.gguf"`.
- **Export from an existing adapter:** `RUN_TRAINING = False`, `RUN_EXPORT = True` and
  `ADAPTER_PATH` set to the adapter folder or Hub repo id.

## How it works (short)

- **Loss masking:** each conversation is rendered with the Qwen chat template (with the tool
  schemas). Only what the assistant generates, from after `<|im_start|>assistant\n` through
  `<|im_end|>` (text and `<tool_call>` blocks), has labels. Everything else is `-100`. The
  notebook prints one example's supervised spans and checks every example.
- **Training:** 4-bit NF4 base, double quantization, fp16 compute (the T4 has no bf16),
  LoRA on all attention and MLP projections, plain `transformers.Trainer` on pre-tokenized data.
- **GGUF export:** llama.cpp `convert_hf_to_gguf.py` (f16) then `llama-quantize` (Q4_K_M).
  Current Ollama can quantize safetensors imports only to its own formats (int4, int8, nvfp4,
  mxfp4, mxfp8), not to Q4_K_M, so it would not match the baseline. The Modelfile copies the
  baseline's `TEMPLATE` and `PARAMETER` lines exactly, so tool calls are formatted the same way.

## Troubleshooting

- **No GPU / CUDA errors at setup:** check Accelerator is a GPU and restart the session.
- **CUDA out of memory in training:** set `MAX_SEQ_LEN = 3072` (more long examples get dropped).
- **pip prints dependency conflicts:** these concern unrelated preinstalled Kaggle packages and
  can be ignored, as long as the version table prints.
- **GGUF conversion fails:** the notebook retries automatically in a separate venv with
  llama.cpp's own requirements. If it still fails, try a newer `LLAMA_CPP_REF` tag.
- **Ollama runs on CPU:** the sanity-check cell runs `ollama ps`; `PROCESSOR` should say
  `100% GPU`. Check `outputs/logs/ollama.log`.
- **Online evaluation is slow or fails with 429 errors:** the Gemini free tier is rate-limited.
  Use a lower `N_EVAL_CONVERSATIONS` for a test run, or a different customer model through
  `ENV_OVERRIDES`.
