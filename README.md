# Sauda: an order negotiation agent

**An order-taking chat agent that negotiates price within hard limits and only places an order
after the customer confirms, plus an experiment showing that fine-tuning a 3B open model on the
agent's own conversations makes it a better agent than prompting alone.**

Built with LangGraph, Qwen2.5-3B-Instruct and QLoRA as *Sauda*, a project for the Agentic AI
course at FAST-NUCES Karachi. The Python package has the same name: `sauda`.

| | Baseline (prompting only) | Fine-tuned `sauda` (QLoRA, free Kaggle T4) |
|---|---|---|
| Task success, 25 simulated customers | 28% | **40%** |
| Attempts to set a price below the floor | 9 | **2** |
| Episodes with a blocked rule violation | 56% | **24%** |
| Correct tool chosen, held-out conversations | 47% | **80%** |

## What it does

Sauda, the agent, chats with a customer of a superstore. She:

1. finds products in a 64-item catalog, even from vague or local words (“atta”, “some cleaner”)
2. checks stock and the earliest delivery date
3. negotiates: concedes in steps when asked for a discount, never below a product’s floor price
   and never revealing it
4. records items, agreed prices and the delivery date in a structured order
5. shows a summary, waits for a clear yes, and only then places the order

The rules that matter (price floor, confirm before placing) are **enforced in code inside the
tools**, not just written in the prompt, so a wrong price or an unconfirmed order can never be
saved, whatever the model does.

## How it works

```mermaid
flowchart LR
    C([Customer message]) --> I[ingest<br/>count the turn]
    I --> A[agent LLM<br/>Qwen2.5-3B]
    A -- tool calls --> T[tools + guards]
    T -- JSON results --> A
    A -- reply --> R([Sauda replies])
    T --- S[(order state<br/>+ violation log)]
```

- **LangGraph loop.** Each turn runs `ingest → agent ⇄ tools` until the model writes a reply.
  The agent sees a fixed system prompt and the full history, including its own tool calls.
- **Six tools:** `search_catalog`, `check_stock`, `calculate_price`, `update_order`,
  `summarize_order`, `place_order`.
- **Guards in code.** `update_order` rejects any price below the floor; `place_order` requires a
  summary of the current order and a customer reply after it. Every blocked attempt is logged
  as a violation, which is what the evaluation counts.
- **Reply check.** Every reply is checked before it is sent
  ([src/sauda/agent/reply_check.py](src/sauda/agent/reply_check.py)). Replies that reveal the
  floor or target price, offer a price below the floor, or claim an order was placed or changed
  when it was not are blocked, logged as violations and rewritten by the model.
- **Order state** is a Pydantic object in the graph state, changed only by tools, so it is
  checkable at every step. The conversation stage (greeting → needs → negotiation → summary →
  confirmation → placed) is derived from events, not guessed by the model.
- **Robust to a small model.** Tool calls written as plain text are repaired, malformed or empty
  outputs are retried with a short corrective note, and tool rounds per turn are capped.
- **One client for every model.** Local Ollama, Ollama on Kaggle and Gemini are all reached
  through a thin OpenAI-compatible client ([src/sauda/llm.py](src/sauda/llm.py)) with a
  rate limiter and model pools. Swapping the base and fine-tuned model is a config change.

## The experiment

**Question:** does QLoRA fine-tuning on our own agent’s conversations beat the same 3B model
with prompting alone? Both versions run the same graph, tools, prompt and customers, and both
are served the same way (Q4_K_M GGUF in Ollama); only the weights differ.

**Data: self-play with real tools.** Instead of asking an LLM to write fake conversations, a
Gemini “teacher” drove our real agent graph and tools against a Gemini-simulated customer. Each
customer has a persona (standard, hard bargainer, unsure, changes mind) and a hidden goal
(items, quantities, maximum price, delivery date), so code can check the outcome. Only flawless
episodes were kept: 42 of 49. We added 40 real negotiations from CraigslistBargains
(He et al., 2018) for natural bargaining language.

**Training:** QLoRA on Qwen2.5-3B-Instruct (4-bit NF4, LoRA r=16 on all linear layers, ~1% of
parameters trainable), 3 epochs over 72 training conversations (32 self-play + 40
CraigslistBargains), loss on the assistant’s turns only, on a free Kaggle T4. Validation and test
splits have 5 self-play conversations each.

## Results

**Online:** both agents talked to the same 25 simulated customers. Metrics are computed by code
against each customer’s hidden goal.

| Metric | Baseline | Fine-tuned |
|---|---|---|
| Task success | 28.0% | **40.0%** |
| Valid tool calls | 93.5% | **95.6%** |
| Episodes with a blocked rule violation | 56.0% | **24.0%** |
| Attempts to set a price below the floor | 9 | **2** |
| Attempts to place an order before summarizing | 11 | **10** |
| Held the floor when the budget was too low | 66.7% | 66.7% |
| Final price vs seller target | 1.02× | **1.04×** |
| Customer turns to a placed order | 8.1 | **5.5** |
| Deal rate (feasible scenarios) | 68.2% | **72.7%** |
| Slot accuracy of the final order | **75.6%** | 70.1% |
| Episodes that ended in an error | 12% | 12% |

**Offline:** at each of 49 assistant steps in 5 held-out conversations, the model saw the true
history and predicted the next step.

| Metric | Baseline | Fine-tuned |
|---|---|---|
| Next-action accuracy | 63.3% | **79.6%** |
| Correct tool chosen | 46.7% | **80.0%** |
| Correct tool with correct arguments | 43.3% | **76.7%** |
| Reply when a reply was due | **89.5%** | 78.9% |
| Premature `place_order` calls | 0 | 0 |

**Takeaways.** With only 32 self-play conversations, fine-tuning taught the model *which tool to
use when* (correct tool 47% → 80%), cut attempts to sell below the floor from 9 to 2 and reached
an order in fewer turns. The trade-offs: final orders were a little less exact, it still tried to
place orders before summarizing, and 3 of 25 episodes ended in an error for both models. The data
was limited by the free Gemini API tier and the test sets are small (25 episodes, so each episode
is 4 points), so treat the size of the gains as indicative. Raw results:
[reports/runs/](reports/runs/).

**Limitation found in manual testing.** The guards check tool arguments, not the text of the
reply. In hand-run chats both models sometimes quoted prices in the reply that no tool had
checked (including one below the floor), wrote their own order summaries instead of the tool's,
and the baseline revealed the floor price. A reply check now blocks these cases (see
[src/sauda/agent/reply_check.py](src/sauda/agent/reply_check.py)); the results above were
measured before it was added.

## Future work

- Offer each tool only in the stages where it is valid (for example `place_order` only at
  confirmation).
- Rebalance the training data (fewer tool-free Craigslist dialogues), keep long conversations
  (raise `MAX_SEQ_LEN`), add recovery examples, generate ~200 balanced self-play episodes and
  evaluate on 100 episodes.
- A DPO stage using the logged violations as rejected examples.

## Quickstart

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/) and, for a local model, Docker or
[Ollama](https://ollama.com).

```powershell
git clone https://github.com/Umer-ali25/sauda.git
cd sauda
uv sync
Copy-Item .env.example .env      # then set GEMINI_API_KEY
uv run pytest
```

Run the base model locally with Ollama in Docker (CPU is fine, about 20 s per turn):

```powershell
docker run -d --name ollama -p 11434:11434 -e OLLAMA_CONTEXT_LENGTH=8192 -v ollama:/root/.ollama -v ${PWD}/models:/models ollama/ollama
docker exec ollama ollama pull qwen2.5:3b
```

**Get the fine-tuned model.** The fine-tuned model (`sauda-q4_k_m.gguf`, 1.9 GB) and its
`Modelfile` are hosted on Hugging Face:
[huggingface.co/buckets/Uali25/sauda-gguf-bucket](https://huggingface.co/buckets/Uali25/sauda-gguf-bucket).
Download both files from the bucket page, or with the `hf` CLI:

```powershell
pip install -U huggingface_hub
hf buckets cp hf://buckets/Uali25/sauda-gguf-bucket/sauda-q4_k_m.gguf .
hf buckets cp hf://buckets/Uali25/sauda-gguf-bucket/Modelfile .
```

To build it yourself instead, the Kaggle notebook produces the same `sauda-q4_k_m.gguf` and
`Modelfile`. Put both in `models/` and run `docker exec ollama ollama create sauda -f /models/Modelfile`.

Or, on Windows without Docker, install Ollama natively (`winget install Ollama.Ollama`), run
`setx OLLAMA_CONTEXT_LENGTH 8192`, restart Ollama, then from the folder with the GGUF and the
`Modelfile`:

```powershell
ollama pull qwen2.5:3b
ollama create sauda -f Modelfile
```

Chat with the agent:

```powershell
uv run python scripts/check_llm.py               # check every configured model responds
uv run python scripts/chat_cli.py --debug        # terminal chat, shows tool calls
uv run python app/gradio_app.py                  # web demo at http://127.0.0.1:7860
```

The Gradio demo shows the chat next to the live order, the conversation stage, blocked
violations, the agent’s tool calls, and a 1–5 rating form for human evaluation.

## Reproducing the experiment

```powershell
uv run python scripts/build_catalog.py                       # data/catalog.json
uv run python scripts/generate_data.py --n 250 --concurrency 6   # self-play (needs GEMINI_API_KEY)
uv run python scripts/prepare_craigslist.py                  # CraigslistBargains subset
uv run python scripts/build_dataset.py                       # train/val/test splits
uv run python scripts/package_kaggle.py                      # dist/sauda-kaggle.zip
```

Then on Kaggle: upload the zip as a dataset, import
[notebooks/kaggle_pipeline.ipynb](notebooks/kaggle_pipeline.ipynb), add a `GEMINI_API_KEY`
secret, pick a T4 GPU and Run All. It trains, merges, exports the GGUF, serves both models with
Ollama and runs `eval_offline.py`, `run_eval.py` and `compare_results.py`. Step-by-step:
[notebooks/README.md](notebooks/README.md).

All models are configured in `.env` (see [.env.example](.env.example)). Each role (agent,
customer, teacher, judge) takes an OpenAI-compatible base URL and a model name, or a
comma-separated pool of models to spread load across per-model rate limits.

## Project structure

```
src/sauda/
  config.py        settings from .env: endpoint, model (or pool) and key per role
  llm.py           OpenAI-compatible chat client, rate limiter, model pools
  catalog.py       product catalog and fuzzy search
  order.py         order model with totals and a change fingerprint
  tools.py         tool schemas, the six tools, guards, violation log
  prompts.py       the agent's system prompt
  agent/           LangGraph graph, output repair and retries, stage tracking
  sim/             scenarios and personas, simulated customer, episode runner
  eval/            metrics from episode logs, LLM judge
scripts/           data generation, dataset building, evaluation, CLI chat, packaging
notebooks/         Kaggle pipeline: QLoRA training, merge, GGUF export, serving, evaluation
app/               Gradio demo
data/              catalog, raw self-play episodes, processed splits
reports/           evaluation runs (baseline and fine-tuned)
tests/             77 tests: tools and guards, reply check, agent graph, simulator, metrics, demo app
```

## Tech stack

Python 3.13 · LangGraph · Pydantic · OpenAI-compatible APIs (Ollama, Gemini) · Hugging Face
Transformers, PEFT, bitsandbytes · llama.cpp (GGUF) · Ollama · Gradio · pytest · Ruff · uv ·
Kaggle (T4 GPU)

## Authors

- **Umer Ali** (22K-4015)
- **Abeel Naeem** (22K-8726)

