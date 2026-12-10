# Sauda: an order negotiation agent

**An order-taking chat agent that negotiates price within hard limits and only places an order
after the customer confirms, plus an experiment showing that fine-tuning a 3B open model on the
agent's own conversations, together with code-level guards around it, makes it a far better
agent than prompting alone.**

Built with LangGraph, Qwen2.5-3B-Instruct and QLoRA as *Sauda*, a project for the Agentic AI
course at FAST-NUCES Karachi. The Python package has the same name: `sauda`.

**Best result: `sauda-v4` with the full harness reaches 60% strict task success over 100
simulated customers (best single run of 25: 72%), up from 4% for the same 3B model with
prompting only.** The Gemini teacher that generated the training data reaches 84%.

| | Baseline (prompting only) | First fine-tune `sauda` (v1) | **`sauda-v4` + harness** | Teacher (Gemini Flash-Lite) |
|---|---|---|---|---|
| Strict task success | 4% | 30% | **65%** (best run 72%) | 84% |
| Hard bargainers | 0% | 23% | **52%** | 64% |
| Valid tool calls | 89.0% | 91.9% | **98.1%** | 100% |
| Episodes with a blocked rule violation | 80% | 36% | **25%** | 12% |
| Attempts to place an order before summarizing | 19 per 25 | 25 per 25 | **0** | 0 |
| Replies revealing the floor or target price | 36 per 25 | 4 per 25 | **1 per 25** | 10 per 25 |
| Conversations evaluated | 25 | 50 | 100 | 25 |

*Strict task success:* the placed order matches the customer's hidden goal (items, quantities,
prices within budget, delivery date) and the episode has **no** rule violation, not even one
that a guard blocked. Each run is 25 simulated customers; the same system varies by ±10–15
points between runs, so results are pooled over several runs (see [Results](#results)).

## What it does

Sauda, the agent, chats with a customer of a superstore. She:

1. finds products in a 64-item catalog, even from vague or local words (“atta”, “some cleaner”)
2. checks stock and the earliest delivery date
3. negotiates: concedes in steps when asked for a discount, never below a product’s floor price
   and never revealing it
4. records items, agreed prices and the delivery date in a structured order
5. shows a summary, waits for a clear yes, and only then places the order

The rules that matter (price floor, confirm before placing, honest replies) are **enforced in
code**, not just written in the prompt, so a wrong price, an unconfirmed order or a false claim
never reaches the customer or the order, whatever the model does.

## How it works

```mermaid
flowchart LR
    C([Customer message]) --> I[ingest<br/>count the turn]
    I --> A[agent LLM<br/>Qwen2.5-3B]
    A -- tool calls --> T[tools + guards]
    T -- JSON results --> A
    A -- reply --> RC{reply check}
    RC -- ok --> R([Sauda replies])
    RC -- blocked: note + retry --> A
    T --- S[(order state<br/>+ violation log)]
```

- **LangGraph loop.** Each turn runs `ingest → agent ⇄ tools` until the model writes a reply.
  The agent sees a fixed system prompt and the full history, including its own tool calls.
- **Six tools:** `search_catalog`, `check_stock`, `calculate_price`, `update_order`,
  `summarize_order`, `place_order`.
- **Guards in code.** `update_order` rejects any price below the floor and refuses changes after
  an order is placed; `place_order` requires a summary of the current order and a customer reply
  after it. Every blocked attempt is logged as a violation, which is what the evaluation counts.
- **Stage-gated tools.** `place_order` is only offered to the model once the customer has seen
  the summary of the current order and replied to it, so it cannot place an order early.
- **Negotiation helper.** `calculate_price` returns a suggested offer for each concession round
  (target first, then stepping towards the floor) and whether it is already the best price, so
  the model never needs to see the floor or target price itself.
- **Offer check.** Before a summary is made, prices the agent offered in its replies are compared
  with the saved order; an agreed price that was never saved holds the summary back with a note
  to save it first.
- **Reply check.** Every reply is checked before it is sent
  ([src/sauda/agent/reply_check.py](src/sauda/agent/reply_check.py)). Replies that reveal the
  floor or target price, offer a price below the floor (in amounts or percentages, product by
  product), claim an order was placed or changed when it was not, invent an order ID, or show a
  self-written summary that does not match the real one are blocked, logged as violations and
  rewritten by the model.
- **Order state** is a Pydantic object in the graph state, changed only by tools, so it is
  checkable at every step. The conversation stage (greeting → needs → negotiation → summary →
  confirmation → placed) is derived from events, not guessed by the model.
- **Robust to a small model.** Tool calls written as plain text are repaired, malformed or empty
  outputs are retried with a corrective note that names the next valid step, and tool rounds per
  turn are capped.
- **One client for every model.** Local Ollama, Ollama on Kaggle and Gemini are all reached
  through a thin OpenAI-compatible client ([src/sauda/llm.py](src/sauda/llm.py)) with a
  rate limiter, model pools and retries on rate limits and server errors.

## The experiment

**Question:** does QLoRA fine-tuning on our own agent’s conversations beat the same 3B model
with prompting alone, and how close can a 3B model get to the teacher that generated its data?
All versions run the same graph, tools, prompt and customers, and all are served the same way
(Q4_K_M GGUF in Ollama).

**Data: self-play with real tools.** Instead of asking an LLM to write fake conversations, a
Gemini “teacher” drove our real agent graph and tools against a Gemini-simulated customer. Each
customer has a persona (standard, hard bargainer, unsure, changes mind) and a hidden goal
(items, quantities, maximum price, delivery date), so code can check the outcome. Only flawless
episodes are kept, and their replies are re-checked with the current reply check.

| | v1 (`sauda`) | v4 (`sauda-v4`) |
|---|---|---|
| Self-play episodes generated / kept | 49 / 42 | 412 / 282 |
| Training conversations | 72 (32 self-play + 40 CraigslistBargains) | 224 (214 self-play + 10 CraigslistBargains) |
| Personas in kept self-play | – | 85 standard, 75 hard bargainer, 61 unsure, 61 changes mind |
| Max sequence length | 4096 | 4608 |
| Validation / test conversations | 5 / 5 | 34 / 34 |

**Training:** QLoRA on Qwen2.5-3B-Instruct (4-bit NF4, LoRA r=16 on all linear layers, ~1% of
parameters trainable), 3 epochs, learning rate 2e-4, loss on the assistant’s turns only, on a
free Kaggle T4 (v4: 180 minutes, validation loss 0.22 → 0.19).

## Results

**Online:** each system talked to the same 25 simulated customers (seed 1000) per run. Metrics
are computed by code against each customer’s hidden goal, with the current scoring (strict
success, and an episode that crashes is never a success). Runs are pooled because the same
system varies by ±10–15 points between runs.

| Metric | Baseline | v1 | v3 | v4 | **v4 + harness** | Teacher |
|---|---|---|---|---|---|---|
| Runs × 25 customers | 1 | 2 | 2 | 3 | **4** | 1 |
| Strict task success (pooled) | 4% | 30% | 36% | 55% | **65%** | 84% |
| Task success per run | 4 | 32 / 28 | 40 / 32 | 52 / 60 / 52 | **52 / 68 / 48 / 72** | 84 |
| Slot accuracy of the final order | 66.1% | 56.3% | 71.7% | **83.2%** | 82.5% | 100% |
| Valid tool calls | 89.0% | 91.9% | 91.2% | **98.5%** | 98.1% | 100% |
| Deal rate (feasible scenarios) | 59.1% | 47.7% | 70.5% | **81.8%** | 80.7% | 95.5% |
| Held the floor when the budget was too low | 0% | 50% | 33% | 33% | **75%** | 67% |
| Episodes with a blocked rule violation | 80% | 36% | 48% | 29% | **25%** | 12% |
| Customer turns to a placed order | 7.5 | 6.0 | 6.1 | 5.7 | **5.5** | 4.7 |

**Success by customer persona (pooled):**

| Persona | Baseline | v1 | v4 | **v4 + harness** | Teacher |
|---|---|---|---|---|---|
| Standard | 17% | 33% | 83% | 75% | 100% |
| Unsure | 0% | 40% | 80% | 75% | 100% |
| Hard bargainer | 0% | 23% | 30% | **52%** | 64% |
| Changes mind | 0% | 33% | 44% | 33% | 100% |

**Blocked violations per 25 conversations:**

| Violation | Baseline | v1 | v4 | **v4 + harness** |
|---|---|---|---|---|
| Place an order before summarizing | 19 | 25 | 3.3 | **0** |
| Reveal the floor or target price | 36 | 4 | 5.3 | **1** |
| Price below the floor (tool or reply) | 41 | 16 | 3 | **3.5** |
| False claim (placed, changed, order ID) | 6 | 6.5 | 5.7 | 8 |
| Self-written summary that does not match | – | – | – | 3.75 |

**Takeaways.**

- **Fine-tuning carries most of the gain.** More and better-balanced self-play data took the
  fine-tuned model from 30% (v1) to 60% (v4), with valid tool calls at 98.5%.
- **The harness adds reliability on top.** Offering `place_order` only at confirmation, the
  negotiation helper and the reply check raised pooled success to 65%, doubled success against
  hard bargainers (30% → 55%), held the floor in 75% of impossible budgets (v4: 33%), and brought
  premature orders to zero.
- **The gap to the teacher** (84%) is now mostly customers who change their mind (33% vs 100%)
  and replies the reply check has to rewrite (false claims and self-written summaries).
- **Limits.** Each run is only 25 conversations (4 points each) and the same system ranges from
  48% to 72%, so differences under ~10 points are within noise. The customers are simulated by
  Gemini. The baseline’s 4% uses the current strict scoring, which also counts blocked replies;
  the original report measured 28% (baseline) and 40% (v1) before the reply check existed.

Raw results for every run: [reports/runs/](reports/runs/) (`baseline_final`, `finetuned_v1_fixed`
and `v1_final`, `finetuned_v3` and `v3_final`, `v4_final_a`, `v4_final_b` and `v4_guards`,
`v4_harness_a` to `v4_harness_d`, `gemini_ceiling`).

**Latest fixes.** Two small harness fixes were made after the last runs and are not in these
numbers: the empty-reply note now names the next valid step (it was in runs `c` and `d`, not
`a` and `b`), and the reply check now attributes a price to the right product when two product
names share a word (“garbage bags” vs “Green Tea (30 bags)”). Re-checking all 2,983 saved agent
replies, the second fix catches 21 below-floor offers that were missed before, with no false
alarms.

## Future work

- More self-play data for customers who change their mind, the weakest persona.
- A DPO stage using the logged violations (and the reply check’s rewrites) as rejected examples.
- Evaluate on more conversations per run, and with human customers in the Gradio demo.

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

**Get the fine-tuned model.** The fine-tuned model `sauda-v4` (`sauda-q4_k_m.gguf`, 1.9 GB) and its
`Modelfile` are hosted on Hugging Face:
[huggingface.co/buckets/Uali25/sauda-gguf-bucket](https://huggingface.co/buckets/Uali25/sauda-gguf-bucket).
Download both files from the bucket page, or with the `hf` CLI:

```powershell
pip install -U huggingface_hub
hf buckets cp hf://buckets/Uali25/sauda-gguf-bucket/sauda-q4_k_m.gguf .
hf buckets cp hf://buckets/Uali25/sauda-gguf-bucket/Modelfile .
```

The first fine-tuned model from the original report (v1, `sauda`) is kept in the bucket's `v1/`
folder (`hf://buckets/Uali25/sauda-gguf-bucket/v1/`).

To build it yourself instead, the Kaggle notebook produces the same `sauda-q4_k_m.gguf` and
`Modelfile`. Put both in `models/` and run `docker exec ollama ollama create sauda-v4 -f /models/Modelfile`.

Or, on Windows without Docker, install Ollama natively (`winget install Ollama.Ollama`), run
`setx OLLAMA_CONTEXT_LENGTH 8192`, restart Ollama, then from the folder with the GGUF and the
`Modelfile`:

```powershell
ollama pull qwen2.5:3b
ollama create sauda-v4 -f Modelfile
```

Set `DEMO_FINETUNED_MODEL=sauda-v4` in `.env` (and `AGENT_MODEL=sauda-v4` to evaluate it), then
chat with the agent:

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
[notebooks/kaggle_pipeline_v4.ipynb](notebooks/kaggle_pipeline_v4.ipynb) (v4; the first
version is [notebooks/kaggle_pipeline.ipynb](notebooks/kaggle_pipeline.ipynb)), add a `GEMINI_API_KEY`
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
  agent/           LangGraph graph, output repair and retries, stage tracking, reply and offer checks
  sim/             scenarios and personas, simulated customer, episode runner
  eval/            metrics from episode logs, LLM judge
scripts/           data generation, dataset building, evaluation, CLI chat, packaging
notebooks/         Kaggle pipeline: QLoRA training, merge, GGUF export, serving, evaluation
app/               Gradio demo
data/              catalog, raw self-play episodes, processed splits
reports/           evaluation runs (baseline and fine-tuned)
tests/             tools and guards, reply and offer checks, loop and retry fixes, agent graph, simulator, metrics, demo app
```

## Tech stack

Python 3.13 · LangGraph · Pydantic · OpenAI-compatible APIs (Ollama, Gemini) · Hugging Face
Transformers, PEFT, bitsandbytes · llama.cpp (GGUF) · Ollama · Gradio · pytest · Ruff · uv ·
Kaggle (T4 GPU)

## Authors

- **Umer Ali** (22K-4015)
- **Abeel Naeem** (22K-8726)

