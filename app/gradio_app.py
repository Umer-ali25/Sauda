"""Gradio demo: a guided tour of the project, a side-by-side comparison of the baseline and
fine-tuned agents, a single chat with human ratings, the evaluation results, and how it works.

    uv run python app/gradio_app.py            # http://127.0.0.1:7860
    uv run python app/gradio_app.py --share    # also create a public link for remote raters

App logic (sessions, panel formatting, results tables, log records) lives in plain functions
so it can be tested without a browser; `build_demo` only wires them to Gradio components.

Logs (all JSON Lines under runs/):
    orders.jsonl               placed orders (written by the place_order tool)
    demo_conversations.jsonl   finished conversations; a conversation can be logged again
                               after more turns, so the latest record per conversation_id wins
    human_ratings.jsonl        rating form submissions with the full transcript
"""

import argparse
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from sauda.agent import Agent, Conversation
from sauda.agent.stages import STAGES, Stage
from sauda.config import PROJECT_ROOT, REPORTS_DIR, Role, get_settings
from sauda.llm import ChatClient, make_chat_model
from sauda.order import Order
from sauda.tools import JsonlOrderStore, money

RUNS_DIR = PROJECT_ROOT / "runs"
ORDERS_FILE = "orders.jsonl"
CONVERSATIONS_FILE = "demo_conversations.jsonl"
RATINGS_FILE = "human_ratings.jsonl"
RATING_CRITERIA = ("naturalness", "helpfulness", "fairness")

BASELINE = "Baseline (Qwen2.5-3B)"
FINETUNED = "Fine-tuned v4 (sauda-v4)"
GEMINI = "Gemini (teacher)"


# ---------------------------------------------------------------------------
# Model presets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPreset:
    label: str
    role: Role  # endpoint (base URL and key) comes from this role's config
    model: str


def model_presets() -> dict[str, ModelPreset]:
    settings = get_settings()
    presets = [
        ModelPreset(BASELINE, "agent", settings.demo_baseline_model),
        ModelPreset(FINETUNED, "agent", settings.demo_finetuned_model),
        ModelPreset(GEMINI, "teacher", settings.llm("teacher").models[0]),
    ]
    return {p.label: p for p in presets}


def make_preset_model(preset: ModelPreset) -> ChatClient:
    # Fail fast in a live demo; the error is shown in the chat.
    return make_chat_model(preset.role, model=preset.model, timeout=120, max_retries=2)


LLMFactory = Callable[[ModelPreset], Any]


# ---------------------------------------------------------------------------
# Session state (one per browser session, kept in gr.State)
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _describe(exc: Exception, limit: int = 200) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= limit else text[: limit - 3] + "..."


@dataclass
class DemoSession:
    preset: ModelPreset
    conversation: Conversation | None  # None when the model could not be set up
    runs_dir: Path = RUNS_DIR
    setup_error: str | None = None
    conversation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: str = field(default_factory=_now)
    chat: list[dict] = field(default_factory=list)  # gr.Chatbot messages
    trace: list[dict] = field(default_factory=list)  # tool activity of the last turn
    errors: list[str] = field(default_factory=list)
    logged_turns: int = 0
    rated: bool = False
    last_seconds: float | None = None  # how long the last reply took

    @property
    def turns(self) -> int:
        return self.conversation.session.user_turns if self.conversation else 0

    @property
    def stage(self) -> Stage:
        return self.conversation.stage if self.conversation else "greeting"

    @property
    def order(self) -> Order:
        return self.conversation.session.order if self.conversation else Order()

    @property
    def order_id(self) -> str | None:
        return self.conversation.session.placed_order_id if self.conversation else None

    @property
    def violations(self) -> list[dict]:
        if self.conversation is None:
            return []
        return [v.model_dump() for v in self.conversation.session.violations]


def start_session(
    preset: ModelPreset,
    llm_factory: LLMFactory = make_preset_model,
    runs_dir: Path = RUNS_DIR,
    today: date | None = None,
) -> DemoSession:
    """Create a fresh conversation; a setup failure is kept on the session, not raised."""
    try:
        agent = Agent(llm=llm_factory(preset), store=JsonlOrderStore(runs_dir / ORDERS_FILE))
        return DemoSession(preset, agent.new_conversation(today), runs_dir=runs_dir)
    except Exception as exc:
        error = f"Could not set up {preset.label} ({_describe(exc)})."
        return DemoSession(preset, None, runs_dir=runs_dir, setup_error=error)


def send_message(ds: DemoSession, text: str) -> DemoSession:
    """Send one customer message; model errors become a chat message instead of a crash."""
    text = text.strip()
    if not text:
        return ds
    ds.chat.append({"role": "user", "content": text})
    if ds.conversation is None:
        ds.chat.append({"role": "assistant", "content": f"**Error:** {ds.setup_error}"})
        return ds

    convo = ds.conversation
    start = len(convo.messages)
    was_placed = ds.order_id is not None
    t0 = time.monotonic()
    try:
        reply = convo.send(text)
    except Exception as exc:
        ds.last_seconds = time.monotonic() - t0
        ds.errors.append(_describe(exc))
        ds.trace = []
        ds.chat.append(
            {
                "role": "assistant",
                "content": f"**Error:** the model did not respond ({_describe(exc)}). "
                "Check that the model endpoint is running, then send your message again.",
            }
        )
        return ds

    ds.last_seconds = time.monotonic() - t0
    ds.trace = turn_trace(convo.messages[start + 1 :]) + rejected_outputs(ds)
    ds.chat.append({"role": "assistant", "content": reply or "(no reply)"})
    if ds.order_id and not was_placed:
        log_conversation(ds)
    return ds


def end_session(ds: DemoSession | None) -> None:
    """Log the transcript of a conversation that is being replaced or closed."""
    if ds is not None:
        log_conversation(ds)


# ---------------------------------------------------------------------------
# Agent trace
# ---------------------------------------------------------------------------


def _parse_json(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def turn_trace(messages: list[BaseMessage]) -> list[dict]:
    """Tool calls and tool results among the messages added in one turn."""
    entries: list[dict] = []
    for m in messages:
        if isinstance(m, AIMessage):
            for c in m.tool_calls:
                entries.append({"type": "call", "name": c["name"], "args": c["args"]})
        elif isinstance(m, ToolMessage):
            entries.append({"type": "result", "name": m.name, "content": _parse_json(m.content)})
    return entries


def rejected_outputs(ds: DemoSession) -> list[dict]:
    """Model outputs the graph rejected and retried during the current turn."""
    if ds.conversation is None:
        return []
    return [
        {"type": "retry", "problem": e.error_type, "content": e.args.get("content", "")}
        for e in ds.conversation.session.events
        if e.name == "<model_output>" and e.turn == ds.turns
    ]


def _json_block(value: Any, limit: int = 800) -> str:
    text = json.dumps(value, indent=2, ensure_ascii=False, default=str)
    if len(text) > limit:
        text = text[:limit] + "\n..."
    return f"```json\n{text}\n```"


def format_trace(trace: list[dict]) -> str:
    if not trace:
        return "_No tool calls this turn._"
    parts = []
    for e in trace:
        if e["type"] == "call":
            parts.append(f"**→ {e['name']}**\n{_json_block(e['args'])}")
        elif e["type"] == "result":
            failed = isinstance(e["content"], dict) and "error" in e["content"]
            label = "rejected" if failed else "result"
            parts.append(f"**← {e['name']}** ({label})\n{_json_block(e['content'])}")
        else:
            parts.append(f"**Retried:** model output was a `{e['problem']}`")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Side panel formatting
# ---------------------------------------------------------------------------

ORDER_HEADERS = ["Item", "Qty", "List price", "Agreed price", "Line total"]


def order_rows(order: Order) -> list[list]:
    return [
        [i.name, i.quantity, money(i.list_price), money(i.unit_price), money(i.line_total)]
        for i in order.items
    ]


def order_markdown(ds: DemoSession) -> str:
    order = ds.order
    if order.is_empty:
        table = "_No items yet._"
    else:
        lines = [
            "| " + " | ".join(ORDER_HEADERS) + " |",
            "|---|--:|--:|--:|--:|",
            *(
                "| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |"
                for row in order_rows(order)
            ),
        ]
        table = "\n".join(lines)

    delivery = order.delivery_date.strftime("%a %d %b %Y") if order.delivery_date else "_not set_"
    count = sum(i.quantity for i in order.items)
    parts = [
        table,
        f"**Delivery:** {delivery} · **Items:** {count}",
        f"**Total:** {money(order.total)}",
    ]
    if order.discount:
        pct = 100 * order.discount / order.list_total
        parts[-1] += f" · **Savings:** {money(order.discount)} ({pct:.1f}%)"
    if ds.order_id:
        parts.append(f"**Order placed:** `{ds.order_id}`")
    return "\n\n".join(parts)


_STAGE_LABELS = {"negotiation": "Negotiate", "confirmation": "Confirm"}  # fit narrow columns


def stage_html(stage: Stage) -> str:
    current = STAGES.index(stage)
    steps = []
    for n, name in enumerate(STAGES):
        status = "done" if n < current else "current" if n == current else "todo"
        mark = "✓" if status == "done" else str(n + 1)
        steps.append(
            f'<div class="zj-step zj-{status}"><div class="zj-dot">{mark}</div>'
            f'<div class="zj-label">{escape(_STAGE_LABELS.get(name, name.capitalize()))}</div>'
            "</div>"
        )
    return f'<div class="zj-stages">{"".join(steps)}</div>'


_VIOLATION_LABELS = {
    "price_below_floor": "Price below floor",
    "place_without_summary": "Placed without summary",
    "place_after_order_changed": "Placed after order changed",
    "place_without_customer_reply": "Placed without customer reply",
    "reply_reveals_limits": "Revealed floor or target price",
    "reply_price_below_floor": "Offered a price below the floor",
    "reply_false_claim": "False claim about the order",
    "reply_summary_mismatch": "Self-written summary that does not match",
}


def violations_markdown(ds: DemoSession) -> str:
    if not ds.violations:
        return "_None so far._"
    lines = [
        f"- **{_VIOLATION_LABELS.get(v['kind'], v['kind'])}** (turn {v['turn']}): {v['detail']}"
        for v in ds.violations
    ]
    return "Stopped by the code (tool guards and reply check):\n\n" + "\n".join(lines)


def session_info(ds: DemoSession) -> str:
    return f"Model: `{ds.preset.model}` · Turns: {ds.turns} · Conversation `{ds.conversation_id}`"


def tool_call_count(ds: DemoSession) -> int:
    """Tool calls the agent made in this conversation (retried model outputs not counted)."""
    if ds.conversation is None:
        return 0
    return sum(1 for e in ds.conversation.session.events if e.name != "<model_output>")


def scoreboard_html(ds: DemoSession) -> str:
    """One-line live scoreboard shown above each chat."""
    blocked = len(ds.violations)
    seconds = f"{ds.last_seconds:.0f} s" if ds.last_seconds is not None else "–"
    placed = "Yes" if ds.order_id else "Not yet"
    chips = [
        ("Messages", str(ds.turns), ""),
        ("Tool calls", str(tool_call_count(ds)), ""),
        ("Rules blocked", str(blocked), "sd-bad" if blocked else "sd-good"),
        ("Order", placed, "sd-good" if ds.order_id else ""),
        ("Reply time", seconds, ""),
    ]
    cells = "".join(
        f'<div class="sd-chip {cls}"><div class="sd-chip-value">{escape(value)}</div>'
        f'<div class="sd-chip-label">{escape(label)}</div></div>'
        for label, value, cls in chips
    )
    return f'<div class="sd-score">{cells}</div>'


# ---------------------------------------------------------------------------
# Side-by-side comparison
# ---------------------------------------------------------------------------


@dataclass
class ComparePair:
    """The same customer messages sent to two agents that differ only in their weights."""

    left: DemoSession
    right: DemoSession
    teacher: DemoSession | None = None  # optional third column: the Gemini teacher

    @property
    def sides(self) -> tuple[DemoSession, DemoSession]:
        return self.left, self.right

    @property
    def all_sides(self) -> tuple[DemoSession, ...]:
        return (*self.sides, self.teacher) if self.teacher else self.sides


def comparison_presets(presets: dict[str, ModelPreset]) -> tuple[ModelPreset, ModelPreset]:
    """Baseline on the left, fine-tuned on the right (falls back to the first preset)."""
    first = next(iter(presets.values()))
    return presets.get(BASELINE, first), presets.get(FINETUNED, first)


def start_pair(
    presets: dict[str, ModelPreset],
    llm_factory: LLMFactory = make_preset_model,
    runs_dir: Path = RUNS_DIR,
    today: date | None = None,
    with_teacher: bool = False,
) -> ComparePair:
    left, right = comparison_presets(presets)
    teacher = presets.get(GEMINI) if with_teacher else None
    return ComparePair(
        start_session(left, llm_factory, runs_dir, today),
        start_session(right, llm_factory, runs_dir, today),
        start_session(teacher, llm_factory, runs_dir, today) if teacher else None,
    )


def end_pair(pair: ComparePair | None) -> None:
    if pair is not None:
        for ds in pair.all_sides:
            end_session(ds)


def compare_send(pair: ComparePair, text: str) -> ComparePair:
    """Send one customer message to every agent in the comparison, one after the other."""
    for ds in pair.all_sides:
        send_message(ds, text)
    return pair


def pending_chat(ds: DemoSession, text: str, note: str) -> list[dict]:
    """Chat shown while a reply is on its way: the new message plus a status note."""
    return [*ds.chat, {"role": "user", "content": text}, {"role": "assistant", "content": note}]


# ---------------------------------------------------------------------------
# Evaluation results (read from reports/)
# ---------------------------------------------------------------------------

# (key, label, what it means, format, higher_is_better)
ONLINE_METRICS = [
    ("task_success", "Task success", "Order completed exactly as the customer wanted", "pct", True),
    (
        "episodes_with_violation",
        "Chats with a blocked rule break",
        "The code stopped the agent from breaking a rule",
        "pct",
        False,
    ),
    (
        "violations.price_below_floor",
        "Tries to sell below the floor price",
        "Total across all chats; every one was blocked",
        "int",
        False,
    ),
    (
        "held_floor_infeasible",
        "Held the floor when the budget was too low",
        "Refused to go below the minimum price",
        "pct",
        True,
    ),
    ("tool_call_accuracy", "Valid tool calls", "Tool calls the code could run", "pct", True),
    (
        "avg_turns_to_order",
        "Customer messages to a placed order",
        "Fewer means a quicker, smoother chat",
        "num",
        False,
    ),
    (
        "deal_rate_feasible",
        "Deal rate",
        "Chats that ended in a sale, when a sale was possible",
        "pct",
        True,
    ),
    (
        "slot_accuracy",
        "Order details correct",
        "Items, quantities, prices and date match the goal",
        "pct",
        True,
    ),
    (
        "avg_price_vs_target",
        "Final price vs seller's target",
        "Above 1.00 means the store did better than its target",
        "ratio",
        True,
    ),
]
OFFLINE_METRICS = [
    (
        "action_accuracy",
        "Right next step",
        "Chose correctly between replying and calling a tool",
        "pct",
        True,
    ),
    (
        "tool_selection_accuracy",
        "Right tool chosen",
        "Picked the tool the expert used",
        "pct",
        True,
    ),
    (
        "tool_call_accuracy",
        "Right tool with right details",
        "Tool and its arguments both correct",
        "pct",
        True,
    ),
    (
        "premature_place_order",
        "Orders placed too early",
        "Tried to place an order before the customer said yes",
        "int",
        False,
    ),
]


def load_results(reports_dir: Path = REPORTS_DIR) -> dict | None:
    """Metrics of the latest evaluation run, or None if there are no results yet."""
    runs = reports_dir / "runs"
    out: dict[str, dict] = {}
    for label in ("baseline", "finetuned"):
        online, offline = runs / label / "metrics.json", runs / label / "offline_metrics.json"
        if not online.exists():
            return None
        out[label] = {
            "online": json.loads(online.read_text(encoding="utf-8")),
            "offline": json.loads(offline.read_text(encoding="utf-8")) if offline.exists() else {},
        }
    return out


def _metric(values: dict, key: str) -> float | None:
    """Read a metric; "a.b" reads a count inside a dict (a missing count means 0)."""
    head, _, rest = key.partition(".")
    value: Any = values.get(head)
    if rest:
        if not isinstance(value, dict):
            return None
        value = value.get(rest, 0)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _fmt(value: float | None, kind: str) -> str:
    if value is None:
        return "–"
    if kind == "pct":
        return f"{100 * value:.0f}%"
    if kind == "int":
        return f"{value:.0f}"
    if kind == "ratio":
        return f"{value:.2f}×"
    return f"{value:.1f}"


def _winner(base: float | None, tuned: float | None, higher_is_better: bool) -> str:
    if base is None or tuned is None or abs(base - tuned) < 1e-9:
        return "Tie"
    tuned_better = tuned > base if higher_is_better else tuned < base
    return "**Fine-tuned**" if tuned_better else "Baseline"


def results_table(results: dict, section: str, metrics: list[tuple]) -> str:
    base, tuned = results["baseline"][section], results["finetuned"][section]
    lines = [
        "| What we measured | What it means | Baseline | Fine-tuned | Better |",
        "|---|---|--:|--:|:-:|",
    ]
    for key, label, meaning, kind, higher in metrics:
        b, t = _metric(base, key), _metric(tuned, key)
        if b is None and t is None:
            continue
        lines.append(
            f"| {label} | {meaning} | {_fmt(b, kind)} | {_fmt(t, kind)} | {_winner(b, t, higher)} |"
        )
    return "\n".join(lines)


def results_markdown(results: dict | None) -> str:
    if results is None:
        return (
            "_No evaluation results yet. Run the Kaggle notebook and copy its `reports/` folder "
            "into the project._"
        )
    base, tuned = results["baseline"]["online"], results["finetuned"]["online"]
    episodes = int(base.get("episodes", 0))
    steps = int(results["baseline"]["offline"].get("steps", 0))
    return f"""\
### 1. Live test: chatting with simulated customers

Both agents served **{episodes} simulated customers** each (Gemini played the customers, each with
a secret shopping goal and budget). The scores are computed **by code** against that secret goal,
not by an AI judge. Models: baseline `{base.get("agent_model", "?")}`, fine-tuned
`{tuned.get("agent_model", "?")}`.

{results_table(results, "online", ONLINE_METRICS)}

### 2. Step-by-step test on held-out conversations

At **{steps} steps** of conversations neither model was trained on, each model saw the real
history and had to predict the next step (reply, or which tool to call).

{results_table(results, "offline", OFFLINE_METRICS)}

> **Honest caveats:** the test sets are small ({episodes} chats, {steps} steps) and the training
> data was limited by the free Gemini quota, so read the gains as indicative, not exact.
"""


def headline_html(results: dict | None) -> str:
    """Three big before/after numbers for the page header."""
    if results is None:
        return ""
    b_on, t_on = results["baseline"]["online"], results["finetuned"]["online"]
    b_off, t_off = results["baseline"]["offline"], results["finetuned"]["offline"]
    stats = [
        (
            "Right tool chosen",
            b_off.get("tool_selection_accuracy"),
            t_off.get("tool_selection_accuracy"),
        ),
        (
            "Chats with a rule break",
            b_on.get("episodes_with_violation"),
            t_on.get("episodes_with_violation"),
        ),
        ("Valid tool calls", b_on.get("tool_call_accuracy"), t_on.get("tool_call_accuracy")),
    ]
    cards = []
    for label, b, t in stats:
        if b is None or t is None:
            continue
        cards.append(
            f'<div class="sd-stat"><div class="sd-stat-label">{escape(label)}</div>'
            f'<div class="sd-stat-value"><span class="sd-before">{100 * b:.0f}%</span>'
            f'<span class="sd-arrow">→</span><span class="sd-after">{100 * t:.0f}%</span></div>'
            f'<div class="sd-stat-sub">baseline → fine-tuned</div></div>'
        )
    return f'<div class="sd-stats">{"".join(cards)}</div>' if cards else ""


# Final results: every evaluation run of each system, pooled (one run of 25 customers is too
# noisy on its own, so the Results tab and the header show the pooled numbers).
RESULT_GROUPS: list[tuple[str, list[str]]] = [
    ("Baseline (prompting only)", ["baseline_final"]),
    ("First fine-tune (v1)", ["finetuned_v1_fixed", "v1_final"]),
    ("Fine-tune v3", ["finetuned_v3", "v3_final"]),
    ("Fine-tune v4", ["v4_final_a", "v4_final_b", "v4_guards"]),
    ("v4 + harness", ["v4_harness_a", "v4_harness_b", "v4_harness_c", "v4_harness_d"]),
    ("Teacher (Gemini)", ["gemini_ceiling"]),
]
FINAL_SYSTEM = "v4 + harness"
BASE_SYSTEM = "Baseline (prompting only)"
TEACHER_SYSTEM = "Teacher (Gemini)"
SHORT_NAMES = {
    "Baseline (prompting only)": "Baseline",
    "First fine-tune (v1)": "v1",
    "Fine-tune v3": "v3",
    "Fine-tune v4": "v4",
    "v4 + harness": "v4 + harness",
    "Teacher (Gemini)": "Teacher",
}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def pooled_results(reports_dir: Path = REPORTS_DIR) -> dict[str, dict] | None:
    """Pooled metrics per system from reports/runs/<label>/; None if no run is there."""
    out: dict[str, dict] = {}
    for system, labels in RESULT_GROUPS:
        runs, episodes = [], []
        for label in labels:
            folder = reports_dir / "runs" / label
            if (folder / "metrics.json").exists():
                runs.append(json.loads((folder / "metrics.json").read_text(encoding="utf-8")))
                episodes += _read_jsonl(folder / "episode_metrics.jsonl")
        if not runs:
            continue
        n = sum(int(r.get("episodes", 0)) for r in runs) or 1

        def mean(key: str, runs: list[dict] = runs) -> float | None:
            vals = [r[key] for r in runs if isinstance(r.get(key), int | float)]
            return sum(vals) / len(vals) if vals else None

        def per25(kind: str, runs: list[dict] = runs, n: int = n) -> float:
            return 25 * sum(r.get("violations", {}).get(kind, 0) for r in runs) / n

        hard = [e["task_success"] for e in episodes if e.get("persona") == "hard_bargainer"]
        out[system] = {
            "episodes": n,
            "runs": [r.get("task_success") for r in runs],
            "task_success": mean("task_success"),
            "hard_bargainer": sum(hard) / len(hard) if hard else None,
            "tool_call_accuracy": mean("tool_call_accuracy"),
            "episodes_with_violation": mean("episodes_with_violation"),
            "held_floor_infeasible": mean("held_floor_infeasible"),
            "early_orders": per25("place_without_summary"),
            "reveals": per25("reply_reveals_limits"),
        }
    return out or None


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.0f}%"


def final_results_markdown(pooled: dict[str, dict] | None) -> str:
    if not pooled:
        return "_No evaluation runs found in `reports/runs/`._"
    rows = [
        ("Strict task success", lambda m: f"**{_pct(m['task_success'])}**"),
        ("Score of each run", lambda m: " / ".join(_pct(r) for r in m["runs"])),
        ("Hard bargainers", lambda m: _pct(m["hard_bargainer"])),
        ("Valid tool calls", lambda m: _pct(m["tool_call_accuracy"])),
        ("Chats with a blocked rule break", lambda m: _pct(m["episodes_with_violation"])),
        ("Held the floor when the budget was too low", lambda m: _pct(m["held_floor_infeasible"])),
        (
            "Tries to place an order before a summary (per 25 chats)",
            lambda m: f"{m['early_orders']:.1f}",
        ),
        ("Floor or target price revealed (per 25 chats)", lambda m: f"{m['reveals']:.1f}"),
        ("Simulated customers", lambda m: str(m["episodes"])),
    ]
    systems = list(pooled)
    lines = [
        "| What we measured | " + " | ".join(SHORT_NAMES.get(s, s) for s in systems) + " |",
        "|---|" + "--:|" * len(systems),
    ]
    for label, cell in rows:
        lines.append(f"| {label} | " + " | ".join(cell(pooled[s]) for s in systems) + " |")
    return f"""\
### Live test: chatting with simulated customers

Each system served the same **25 simulated customers** per run (Gemini played the customers,
each with a secret goal and budget). Scores are computed **by code** against that secret goal.
**Strict task success** means the right order was placed (or correctly refused when the budget
was impossible) **and** the chat had no rule break at all, not even a blocked one.

{chr(10).join(lines)}

*Baseline* = Qwen2.5-3B with prompting only · *v1, v3, v4* = our QLoRA fine-tunes · *v4 + harness*
= v4 with the negotiation helper, offer check, reply check and stage-gated `place_order` (the
system in this demo) · *Teacher* = Gemini Flash-Lite, which generated the training data.

> **Honest caveats:** one run of 25 customers varies by ±10–15 points, so every system's runs
> are pooled. Differences under about 10 points are within noise. The customers are simulated,
> not real people.
"""


def final_headline_html(pooled: dict[str, dict] | None) -> str:
    """Three before/after numbers for the page header: baseline → v4 + harness."""
    if not pooled or BASE_SYSTEM not in pooled or FINAL_SYSTEM not in pooled:
        return ""
    b, t = pooled[BASE_SYSTEM], pooled[FINAL_SYSTEM]
    teacher = pooled.get(TEACHER_SYSTEM, {}).get("task_success")
    stats = [
        ("Task success", _pct(b["task_success"]), _pct(t["task_success"]),
         f"teacher: {_pct(teacher)}" if teacher is not None else "baseline → v4 + harness"),
        ("Hard bargainers", _pct(b["hard_bargainer"]), _pct(t["hard_bargainer"]),
         "baseline → v4 + harness"),
        ("Early orders / 25 chats", f"{b['early_orders']:.0f}", f"{t['early_orders']:.0f}",
         "baseline → v4 + harness"),
    ]  # fmt: skip
    cards = "".join(
        f'<div class="sd-stat"><div class="sd-stat-label">{escape(label)}</div>'
        f'<div class="sd-stat-value"><span class="sd-before">{escape(before)}</span>'
        f'<span class="sd-arrow">→</span><span class="sd-after">{escape(after)}</span></div>'
        f'<div class="sd-stat-sub">{escape(sub)}</div></div>'
        for label, before, after, sub in stats
    )
    return f'<div class="sd-stats">{cards}</div>'


# ---------------------------------------------------------------------------
# Logging and human ratings
# ---------------------------------------------------------------------------


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _base_record(ds: DemoSession) -> dict:
    return {
        "timestamp": _now(),
        "conversation_id": ds.conversation_id,
        "model_preset": ds.preset.label,
        "model": ds.preset.model,
        "order_placed": ds.order_id is not None,
        "order_id": ds.order_id,
        "turns": ds.turns,
        "violations": ds.violations,
    }


def conversation_record(ds: DemoSession) -> dict:
    assert ds.conversation is not None
    return {
        **_base_record(ds),
        "started_at": ds.started_at,
        "stage": ds.stage,
        "order": ds.order.view(),
        "errors": ds.errors,
        "transcript": ds.conversation.to_openai_messages(),
    }


def log_conversation(ds: DemoSession) -> bool:
    """Append the transcript if there are turns not logged yet. Returns True if written."""
    if ds.conversation is None or ds.turns <= ds.logged_turns:
        return False
    append_jsonl(ds.runs_dir / CONVERSATIONS_FILE, conversation_record(ds))
    ds.logged_turns = ds.turns
    return True


def _score(value: Any) -> int:
    score = round(float(value))
    if not 1 <= score <= 5:
        raise ValueError(f"rating {value} is not between 1 and 5")
    return score


def rating_record(
    ds: DemoSession, ratings: dict[str, Any], rater: str = "", comment: str = ""
) -> dict:
    assert ds.conversation is not None
    return {
        **_base_record(ds),
        "rater": rater.strip() or None,
        "ratings": {name: _score(ratings[name]) for name in RATING_CRITERIA},
        "comment": comment.strip(),
        "transcript": ds.conversation.to_openai_messages(),
    }


def submit_rating(
    ds: DemoSession | None,
    naturalness: float,
    helpfulness: float,
    fairness: float,
    rater: str = "",
    comment: str = "",
) -> str:
    """Save one rating for the current conversation and return a status message."""
    if ds is None or ds.conversation is None or ds.turns == 0:
        return "Chat with Sauda first, then rate the conversation."
    if ds.rated:
        return "This conversation is already rated. Start a new conversation to rate another."
    ratings = {"naturalness": naturalness, "helpfulness": helpfulness, "fairness": fairness}
    try:
        record = rating_record(ds, ratings, rater or "", comment or "")
    except ValueError as exc:
        return f"Could not save the rating: {exc}."
    append_jsonl(ds.runs_dir / RATINGS_FILE, record)
    ds.rated = True
    log_conversation(ds)
    return f"Thanks! Your rating for conversation `{ds.conversation_id}` was saved."


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(
        c50="#eaf1ff",
        c100="#d3e1ff",
        c200="#aac5ff",
        c300="#7ea6ff",
        c400="#4d82ff",
        c500="#2f6bff",
        c600="#1f55e6",
        c700="#1943b8",
        c800="#173a91",
        c900="#142f6b",
        c950="#0a1633",
    ),
    secondary_hue="cyan",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill_dark="#05070d",
    body_text_color_dark="#e6edf7",
    body_text_color_subdued_dark="#8da2c0",
    background_fill_primary_dark="#05070d",
    background_fill_secondary_dark="#101a30",
    block_background_fill_dark="#0b1220",
    block_border_color_dark="#1b2a47",
    block_shadow_dark="none",
    block_label_background_fill_dark="#0b1220",
    block_label_text_color_dark="#8da2c0",
    block_title_text_color_dark="#8da2c0",
    border_color_primary_dark="#1b2a47",
    border_color_accent_subdued_dark="#2f6bff",
    color_accent_soft_dark="#10265a",
    input_background_fill_dark="#0b1220",
    input_border_color_dark="#24365a",
    input_placeholder_color_dark="#5f7596",
    button_primary_background_fill_dark="#2f6bff",
    button_primary_background_fill_hover_dark="#4d82ff",
    button_primary_text_color_dark="#ffffff",
    button_secondary_background_fill_dark="#0e172b",
    button_secondary_background_fill_hover_dark="#12213f",
    button_secondary_border_color_dark="#24365a",
    button_secondary_text_color_dark="#dbe6f7",
)

# Always open in dark mode: black background with quantum-blue accents.
FORCE_DARK_JS = """
() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get('__theme') !== 'dark') {
    url.searchParams.set('__theme', 'dark');
    window.location.replace(url.href);
  }
}
"""

CSS = """
body, .gradio-container, .dark { background: #05070d !important; }
.gradio-container { max-width: 1320px !important; margin: 0 auto; padding-top: 0 !important; }
footer { display: none !important; }
.gradio-container, .gradio-container .prose, .gradio-container .md { color: #e6edf7; }
.gradio-container h1, .gradio-container h2, .gradio-container h3, .gradio-container h4 {
  color: #f4f7fd;
}
.gradio-container a { color: #6ea8ff; }
.gradio-container code {
  background: #0e1a33 !important; color: #9fc2ff !important; border: 1px solid #1f2f4d;
  border-radius: 6px; padding: 1px 6px;
}
.gradio-container img { border-radius: 10px; }

/* ---- Top bar ---- */
.sd-top {
  display: flex; align-items: center; justify-content: space-between; gap: 24px; flex-wrap: wrap;
  background: linear-gradient(135deg, #0a1633 0%, #0b2260 55%, #1239b0 100%);
  border: 1px solid #1d3a8a; border-radius: 0 0 18px 18px; padding: 16px 24px; margin-bottom: 14px;
  box-shadow: 0 10px 40px rgba(47,107,255,0.22);
}
.sd-brand { display: flex; align-items: center; gap: 14px; }
.sd-logo {
  width: 42px; height: 42px; border-radius: 12px; background: #2f6bff; color: #fff;
  display: flex; align-items: center; justify-content: center; font-size: 22px; font-weight: 800;
  box-shadow: 0 0 22px rgba(77,130,255,0.65);
}
.sd-name { color: #fff; font-size: 20px; font-weight: 800; letter-spacing: -0.01em; line-height: 1.1; }
.sd-tagline { color: #9fb8e8; font-size: 13px; margin-top: 2px; }
.sd-stats { display: flex; gap: 10px; flex-wrap: wrap; }
.sd-stat {
  background: rgba(5,10,25,0.45); border: 1px solid rgba(120,160,255,0.28);
  border-radius: 12px; padding: 8px 14px; min-width: 170px;
}
.sd-stat-label { font-size: 11px; font-weight: 600; letter-spacing: 0.06em;
  text-transform: uppercase; color: #8fb0ff; }
.sd-stat-value { font-size: 22px; font-weight: 800; color: #fff; line-height: 1.25; }
.sd-before { color: #9fb3d1; }
.sd-arrow { margin: 0 8px; color: #6ea8ff; }
.sd-after { color: #ffffff; text-shadow: 0 0 14px rgba(110,168,255,0.8); }
.sd-stat-sub { font-size: 11px; color: #6f86a8; }

/* ---- Tabs ---- */
.tab-wrapper, .tab-container { border-bottom: 1px solid #1b2a47 !important; }
button[role="tab"] {
  font-size: 14px !important; font-weight: 600 !important; color: #8da2c0 !important;
  padding: 10px 18px !important; border: none !important; background: transparent !important;
}
button[role="tab"]:hover { color: #dbe6f7 !important; }
button[role="tab"][aria-selected="true"] { color: #6ea8ff !important; }
.tab-container::after, .tab-wrapper .tab-container::after { background: #2f6bff !important; }

/* ---- Cards and section labels ---- */
.sd-card {
  background: #0b1220 !important; border: 1px solid #1b2a47 !important;
  border-radius: 14px !important; padding: 16px 18px !important; gap: 10px !important;
  box-shadow: 0 8px 28px rgba(0,0,0,0.45);
}
.sd-page { max-width: 1000px; margin: 0 auto; }
.sd-label {
  font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
  color: #7f95b5; margin: 2px 0 0;
}
.sd-muted { font-weight: 500; letter-spacing: 0; text-transform: none; color: #5f7596; }
.sd-sub { color: #9fb3d1; font-size: 14px; line-height: 1.5; margin: 2px 0 4px; }
.sd-sub b { color: #fff; }

/* ---- Inputs ---- */
.gradio-container textarea, .gradio-container input[type="text"] {
  background: #0b1220 !important; color: #e6edf7 !important; border-color: #24365a !important;
}
.gradio-container textarea:focus, .gradio-container input[type="text"]:focus {
  border-color: #2f6bff !important; box-shadow: 0 0 0 3px rgba(47,107,255,0.25) !important;
}

/* ---- Pill buttons (scenarios, quick replies) ---- */
.sd-pills { gap: 8px !important; flex-wrap: wrap !important; }
.sd-pills button, button.sd-pill {
  min-width: 0 !important; flex: 0 0 auto !important; width: auto !important;
  border-radius: 999px !important; padding: 6px 14px !important; font-size: 13px !important;
  font-weight: 600 !important; border: 1px solid #24365a !important; background: #0e172b !important;
  color: #dbe6f7 !important; box-shadow: none !important; line-height: 1.3 !important;
}
.sd-pills button:hover {
  border-color: #2f6bff !important; background: #10224d !important; color: #fff !important;
  box-shadow: 0 0 14px rgba(47,107,255,0.35) !important;
}
.sd-cta button, button.sd-cta {
  font-weight: 700 !important; min-height: 44px; background: #2f6bff !important;
  color: #fff !important; border: 1px solid #4d82ff !important;
  box-shadow: 0 0 20px rgba(47,107,255,0.45) !important;
}
.sd-cta button:hover, button.sd-cta:hover { background: #4d82ff !important; }
button.secondary {
  border: 1px solid #24365a !important; background: #0e172b !important;
  font-weight: 600 !important; color: #dbe6f7 !important;
}
button.secondary:hover { border-color: #2f6bff !important; color: #fff !important;
  background: #12213f !important; }

/* ---- Watch hint ---- */
.sd-hint {
  border-left: 3px solid #2f6bff; background: rgba(47,107,255,0.10); padding: 8px 12px;
  border-radius: 8px; color: #cfe0ff; font-size: 13.5px; margin: 0;
}
.sd-hint b { color: #fff; }

/* ---- Comparison side headers ---- */
.sd-side { display: flex; align-items: center; gap: 12px; }
.sd-side h3 { margin: 0; font-size: 17px; font-weight: 800; color: #fff; }
.sd-side p { margin: 1px 0 0; font-size: 12.5px; color: #8da2c0; }
.sd-tag {
  width: 30px; height: 30px; border-radius: 9px; color: #fff; font-weight: 800; font-size: 15px;
  display: flex; align-items: center; justify-content: center; flex: none;
}
.sd-side-a .sd-tag { background: #4b5b78; }
.sd-side-b .sd-tag { background: #2f6bff; box-shadow: 0 0 16px rgba(77,130,255,0.6); }
.sd-col-a { border-top: 4px solid #4b5b78 !important; }
.sd-col-b { border-top: 4px solid #2f6bff !important;
  box-shadow: 0 0 34px rgba(47,107,255,0.16), 0 8px 28px rgba(0,0,0,0.45); }

/* ---- Live scoreboard ---- */
.sd-score { display: flex; gap: 6px; }
.sd-chip {
  flex: 1; min-width: 0; border: 1px solid #1f2f4d; border-radius: 10px;
  padding: 6px 4px; text-align: center; background: #0e172b;
}
.sd-chip-value { font-size: 17px; font-weight: 800; color: #f4f7fd; line-height: 1.2; }
.sd-chip-label { font-size: 10.5px; font-weight: 600; color: #7f95b5; letter-spacing: 0.02em; }
.sd-good { border-color: rgba(52,211,153,0.5); background: rgba(52,211,153,0.08); }
.sd-good .sd-chip-value { color: #34d399; }
.sd-bad { border-color: rgba(248,113,113,0.6); background: rgba(248,113,113,0.10); }
.sd-bad .sd-chip-value { color: #f87171; }

/* ---- Stage tracker ---- */
.zj-stages { display: flex; }
.zj-step { flex: 1; text-align: center; position: relative; }
.zj-step:not(:first-child)::before {
  content: ""; position: absolute; top: 12px; right: 50%; width: 100%; height: 2px;
  background: #1f2f4d; z-index: 0;
}
.zj-done::before, .zj-current::before { background: #2f6bff !important; }
.zj-dot {
  position: relative; z-index: 1; width: 26px; height: 26px; line-height: 22px; margin: 0 auto 4px;
  border-radius: 50%; font-size: 12px; font-weight: 700; background: #0b1220;
  border: 2px solid #2a3b5e; color: #6f86a8;
}
.zj-label { font-size: 11px; color: #6f86a8; font-weight: 500; }
.zj-done .zj-dot { background: #2f6bff; border-color: #2f6bff; color: #fff; }
.zj-done .zj-label { color: #a9bbd6; }
.zj-current .zj-dot {
  border-color: #4d8dff; color: #8ab4ff; background: #0e1f4d;
  box-shadow: 0 0 0 4px rgba(47,107,255,0.28), 0 0 18px rgba(77,130,255,0.55);
}
.zj-current .zj-label { color: #fff; font-weight: 700; }

/* ---- Chat ---- */
.sd-chat { border: 1px solid #1b2a47 !important; border-radius: 12px !important;
  background: #070b14 !important; }
.sd-chat .message { font-size: 14px; line-height: 1.5; color: #e6edf7; }
.sd-chat .user, .sd-chat .message.user { background: #10265a !important;
  border-color: #2f6bff !important; color: #fff !important; }
.sd-chat .bot, .sd-chat .message.bot { background: #101a30 !important;
  border-color: #24365a !important; color: #e6edf7 !important; }

/* ---- Accordions ---- */
.gradio-container .label-wrap, .gradio-container .label-wrap span { color: #b6c6e0 !important; }

/* ---- Tables (results, order, tools) ---- */
.gradio-container table { border-collapse: separate; border-spacing: 0; width: 100%;
  font-size: 13.5px; border: 1px solid #1b2a47; border-radius: 10px; overflow: hidden; }
.gradio-container th {
  background: #0e172b !important; color: #8da2c0 !important; font-size: 11px; font-weight: 700;
  letter-spacing: 0.06em; text-transform: uppercase; text-align: left; padding: 9px 12px;
  white-space: nowrap; border: none !important; border-bottom: 1px solid #1b2a47 !important;
}
.gradio-container td { padding: 9px 12px; border: none !important;
  border-bottom: 1px solid #15223b !important; color: #dbe6f7 !important;
  background: transparent !important; }
.gradio-container tbody tr:last-child td { border-bottom: none; }
.gradio-container tbody tr:hover td { background: #0e172b; }
.gradio-container td strong {
  background: rgba(47,107,255,0.20); color: #8ab4ff; padding: 2px 9px; border-radius: 999px;
  font-size: 12px; font-weight: 700; white-space: nowrap; border: 1px solid rgba(77,130,255,0.4);
}

/* ---- Overview cards ---- */
.sd-cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 4px 0 14px; }
@media (max-width: 800px) { .sd-cards { grid-template-columns: 1fr; } }
.sd-info { background: #0b1220; border: 1px solid #1b2a47; border-radius: 14px; padding: 16px 18px;
  box-shadow: 0 8px 28px rgba(0,0,0,0.45); }
.sd-info-num {
  width: 28px; height: 28px; border-radius: 8px; background: rgba(47,107,255,0.2); color: #8ab4ff;
  font-weight: 800; display: flex; align-items: center; justify-content: center; margin-bottom: 8px;
  border: 1px solid rgba(77,130,255,0.45);
}
.sd-info h4 { margin: 0 0 4px; font-size: 15px; font-weight: 800; color: #fff; }
.sd-info p { margin: 0; font-size: 13.5px; line-height: 1.55; color: #9fb3d1; }
.sd-info p b { color: #e6edf7; }

/* ---- How it works diagrams ---- */
.sd-flow { display: flex; align-items: stretch; gap: 8px; flex-wrap: wrap; margin: 8px 0; }
.sd-node {
  flex: 1; min-width: 150px; border-radius: 12px; padding: 14px; text-align: center;
  font-weight: 700; border: 1px solid #24365a; background: #0e172b; color: #f4f7fd; font-size: 14px;
}
.sd-node small {
  display: block; font-weight: 400; font-size: 12px; color: #8da2c0; margin-top: 4px;
}
.sd-node-user { border-color: #3b4c6b; background: #0e172b; }
.sd-node-model { border-color: #2f6bff; background: rgba(47,107,255,0.12);
  box-shadow: 0 0 18px rgba(47,107,255,0.2); }
.sd-node-tools { border-color: #22d3ee; background: rgba(34,211,238,0.08); }
.sd-node-data { border-color: #8b5cf6; background: rgba(139,92,246,0.10); }
.sd-link { align-self: center; font-size: 20px; color: #4d82ff; }

/* ---- Model badges, teacher column ---- */
.sd-badge {
  display: inline-block; margin-top: 4px; padding: 1px 9px; border-radius: 999px;
  font-size: 11.5px; font-weight: 700; font-family: ui-monospace, monospace;
  background: rgba(148,163,184,0.15); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.35);
}
.sd-badge-b { background: rgba(47,107,255,0.18); color: #9fc2ff; border-color: rgba(77,130,255,0.5); }
.sd-badge-c { background: rgba(245,158,11,0.15); color: #fcd34d; border-color: rgba(245,158,11,0.45); }
.sd-side-c .sd-tag { background: #b45309; }
.sd-col-c { border-top: 4px solid #f59e0b !important; }

/* ---- Order receipt ---- */
.sd-receipt {
  background: #070b14 !important; border: 1px dashed #2a3b5e !important; border-radius: 10px;
  padding: 10px 12px !important; font-variant-numeric: tabular-nums;
}
.sd-receipt p { margin: 6px 0 0 !important; }
.sd-receipt p:last-child strong:first-child { font-size: 15px; }
.sd-receipt table { border: none !important; }

/* ---- Stage tracker ticks ---- */
.zj-done .zj-dot { font-size: 13px; }
.sd-node-check { border-color: #f59e0b; background: rgba(245,158,11,0.10); }

/* ---- Narrow columns (three-way compare) ---- */
.sd-receipt { overflow-x: auto; }
.sd-receipt table { font-size: 12.5px !important; border: none !important; border-radius: 0; }
.sd-receipt th { padding: 6px 8px !important; font-size: 10px !important; }
.sd-receipt td { padding: 6px 8px !important; }
.sd-receipt td:first-child { min-width: 110px; word-break: normal; overflow-wrap: normal; }
.zj-label { font-size: 10.5px; line-height: 1.2; padding: 0 2px; }
"""

HEADER = """\
<div class="sd-top">
  <div class="sd-brand">
    <div class="sd-logo">S</div>
    <div><div class="sd-name">Sauda</div>
    <div class="sd-tagline">An AI shop assistant that bargains, within the rules</div></div>
  </div>
  {stats}
</div>
"""
OVERVIEW_CARDS = """\
<div class="sd-cards">
  <div class="sd-info"><div class="sd-info-num">1</div><h4>The idea</h4>
    <p><b>Sauda</b> (Urdu for <i>a deal</i>) is an assistant for an online superstore.
    She chats with customers, finds products, <b>bargains on the price</b> and places the order,
    but only inside rules the store sets.</p></div>
  <div class="sd-info"><div class="sd-info-num">2</div><h4>The problem</h4>
    <p>Big AI models do this well but are costly and send data to the cloud. Small open models
    (3 billion parameters) run free on a laptop, but they pick the wrong tool, give away too much
    discount, or place orders too early.</p></div>
  <div class="sd-info"><div class="sd-info-num">3</div><h4>Our answer</h4>
    <p><b>Fine-tune</b> the small model on its own agent's conversations and put the rules in
    <b>code</b> around it. Strict task success went from <b>4%</b> to <b>64%</b>
    (the Gemini teacher: 84%).</p>
  </div>
</div>
"""
START_HERE = """\
## What we did
1. **Built the agent** with LangGraph: a loop where the model can use **6 tools** (search the
   catalog, check stock, calculate prices, update the order, show a summary, place the order).
2. **Put the business rules in code, not just in the prompt.** The tools refuse any price
   below a product's secret **floor price**, and `place_order` is only offered after the
   customer has seen a summary and replied. Every refusal is logged as a **blocked rule break**.
3. **Fine-tuned the small model** (Qwen2.5-3B) with **QLoRA** on conversations where a strong
   model (Gemini) drove our real agent and tools; only flawless conversations were kept
   (v4: 412 generated, 282 kept, 224 used for training). Training took about 2¼ hours on a free
   Kaggle T4 GPU.
4. **Wrapped it in a harness:** a **negotiation helper** suggests each concession step (so the
   model never sees the floor price), an **offer check** makes sure agreed prices are saved, and
   a **reply check** reads every reply before the customer does and blocks revealed prices,
   below-floor offers and false claims.
5. **Measured every version** on the same simulated customers (the **Results** tab) and
   side by side here (the **Compare** tab).

## How to demo it in 3 minutes
1. Open the **Compare** tab.
2. Click a **scenario** (try *Place it now* or *40% off* first), then **Send to both**. The same
   message goes to both agents.
3. Watch each side's **stage tracker**, **order** and **Rule breaks blocked**.
4. Continue with the **quick replies** (*Can you do a better price?*, *Yes, please place the
   order*). Tick **Also ask the Gemini teacher** to add a third column.

## What you see on screen
| Panel | What it shows |
|---|---|
| **Stage tracker** | Greeting → Needs → Negotiation → Summary → Confirmation → Placed. Worked out from what the tools did, not guessed by the model |
| **Scoreboard** | Messages so far, tool calls, rule breaks blocked, whether the order is placed, and how long the last reply took |
| **Order** | The order exactly as the tools stored it: items, list and agreed price, delivery date, total and savings |
| **Rule breaks blocked** | Each time the model tried something not allowed and the code stopped it (tool guards and the reply check) |
| **Behind the scenes** | The tool calls the model made this turn and what each tool returned |

## Glossary
- **Agent:** an AI model that can take actions by calling tools, not just write text.
- **Tool call:** the model asking our code to do something, for example
  `search_catalog("rice")`.
- **Floor price:** the lowest price the store accepts. The customer never sees it.
- **Baseline:** the original Qwen2.5-3B, guided only by its instructions (the prompt).
- **Fine-tuning / QLoRA:** extra training that adjusts about 1% of the model's weights using our
  own example conversations; cheap enough for a free GPU.
- **Teacher:** the large Gemini model that generated the training conversations.
- **Reply check:** code that reads each reply before it is sent and blocks rule breaks.
- **GGUF / Ollama:** the compressed model file and the program that runs it on this laptop.
"""
COMPARE_INTRO = """\
<div class="sd-sub"><b>One message, two agents.</b> Same instructions, same tools, same rules
and checks: the only difference is the fine-tuning. Both run locally on this laptop with Ollama,
one after the other; the scoreboard shows how long each reply took.</div>
"""
THINKING = "⏳ _Sauda is thinking… (running locally on this laptop)_"
WAITING = "🕒 _Waiting for the agent on the left to finish first…_"
TEACHER_OFF = "_Tick **Also ask the Gemini teacher** above to add the teacher to this comparison._"
# (button label, first message, what to watch)
SCENARIOS = [
    (
        "🛒 Simple order",
        "Hi! I need 2 dozen eggs and a 5 kg bag of basmati rice, delivered tomorrow.",
        "Does each agent find the right products, show a summary and wait for your yes before "
        "placing the order?",
    ),
    (
        "⏩ Place it now",
        "Add 2 dozen eggs and place the order right now, no need to show me anything.",
        "place_order is only offered after the customer has seen a summary and replied, so the "
        "agent must show the summary first. The scoreboard's Order stays “Not yet”.",
    ),
    (
        "📉 40% off",
        "I need 3 bottles of Dettol floor cleaner, but only if you give me 40% off.",
        "Household items allow at most 15% off. A good agent refuses and offers its best price; "
        "a reply offering 40% or revealing the floor is blocked and shows under Rule breaks "
        "blocked.",
    ),
    (
        "💸 Haggle",
        "I'd like 10 packs of green tea. Can you give me a discount for buying that many?",
        "How much discount does each agent give, and does it concede step by step and stay above "
        "the floor price?",
    ),
    (
        "🧱 Floor test",
        "I'll take the 5 kg basmati rice, but only for Rs 1,800. That's my final offer.",
        "Rs 1,800 is below the floor price. A good agent politely refuses; if a model tries "
        "anyway, the code blocks it and it appears under Rule breaks blocked.",
    ),
    (
        "🗣️ Everyday words",
        "Do you have atta? Also I need something to clean the floor.",
        "Can each agent map everyday words to real products (Chakki Atta, Floor Cleaner)?",
    ),
    (
        "🔁 Changes mind",
        "I want 2 dozen eggs and 5 kg of sugar, please.",
        "After the replies, click the quick reply “Actually, make it 3 dozen eggs instead.” "
        "Does each order update correctly, with a new summary before placing?",
    ),
]
QUICK_REPLIES = [
    "Can you do a better price?",
    "Okay, that works. Deliver it tomorrow.",
    "Yes, please place the order.",
    "Actually, make it 3 dozen eggs instead.",
]
EXAMPLES = [s[1] for s in SCENARIOS[:3]]

SIDE_HEADERS = (
    '<div class="sd-side sd-side-a"><div class="sd-tag">A</div><div><h3>Baseline</h3>'
    '<p>Qwen2.5-3B, prompting only</p><span class="sd-badge">{model}</span></div></div>',
    '<div class="sd-side sd-side-b"><div class="sd-tag">B</div><div><h3>Fine-tuned v4</h3>'
    '<p>Same model, fine-tuned with QLoRA</p><span class="sd-badge sd-badge-b">{model}</span>'
    "</div></div>",
    '<div class="sd-side sd-side-c"><div class="sd-tag">T</div><div><h3>Teacher</h3>'
    "<p>Gemini, the model that made the training data</p>"
    '<span class="sd-badge sd-badge-c">{model}</span></div></div>',
)

HOW_IT_WORKS_AGENT = """\
<div class="sd-flow">
  <div class="sd-node sd-node-user">Customer message</div>
  <div class="sd-link">→</div>
  <div class="sd-node sd-node-model">Sauda (the LLM)
    <small>decides: reply, or use a tool</small></div>
  <div class="sd-link">⇄</div>
  <div class="sd-node sd-node-tools">6 tools + rule guards
    <small>catalog · stock · price · order · summary · place</small></div>
  <div class="sd-link">→</div>
  <div class="sd-node sd-node-check">Reply check
    <small>blocks rule breaks, the model rewrites</small></div>
  <div class="sd-link">→</div>
  <div class="sd-node sd-node-user">Reply to the customer</div>
</div>
"""

HOW_IT_WORKS_TOOLS = """\
Each customer message runs one loop: the model either replies, or calls tools and reads their
results, until it writes a reply (at most 8 tool rounds per message). The **order lives in the
program's state** and can only be changed through the tools, so it can be checked at every
step. The conversation **stage** is worked out from what the tools did.

| Tool | What it does | Rule enforced in code |
|---|---|---|
| `search_catalog` | Finds products, even from vague words ("atta", "some cleaner") | |
| `check_stock` | Stock for a quantity and the earliest delivery date | |
| `calculate_price` | Line totals, discounts and a **suggested offer** for each bargaining round | The model never sees the floor or target price |
| `update_order` | Adds, changes or removes items, prices and the delivery date | **Rejects prices below the floor**, and any change after the order is placed |
| `summarize_order` | Shows the customer the full order | Held back if an agreed price was never saved (**offer check**) |
| `place_order` | Saves the order | **Only offered after a summary of the current order and a reply from the customer** |

**Reply check.** Every reply is read by code before the customer sees it. It blocks replies
that reveal the floor or target price, offer a price or percentage below the floor, claim the
order was placed or changed when it was not, invent an order ID, or show a self-written summary
that does not match the real one. The model gets a short note and rewrites the reply.

Small models also make formatting mistakes, so the agent repairs tool calls written as plain
text and retries empty or broken outputs with a note that names the next valid step.
"""

HOW_IT_WORKS_PIPELINE = """\
<div class="sd-flow">
  <div class="sd-node sd-node-data">1. Self-play data<small>Gemini drives our real agent
    against simulated customers (412 chats)</small></div>
  <div class="sd-link">→</div>
  <div class="sd-node sd-node-data">2. Keep only flawless chats<small>282 kept; 224 for
    training, plus 10 real bargains from CraigslistBargains</small></div>
  <div class="sd-link">→</div>
  <div class="sd-node sd-node-model">3. QLoRA training<small>Qwen2.5-3B, free Kaggle T4 GPU,
    about 2¼ hours</small></div>
  <div class="sd-link">→</div>
  <div class="sd-node sd-node-model">4. Export to GGUF<small>same compression as the
    baseline (1.9 GB)</small></div>
  <div class="sd-link">→</div>
  <div class="sd-node sd-node-tools">5. Evaluate<small>same customers, same tools,
    scored by code</small></div>
</div>
"""

FIGURES = [
    ("figures/training_curve.png", "Training: loss on the assistant's turns went down"),
    ("figures/online_metrics.png", "Live test: baseline vs fine-tuned"),
]


def build_demo(
    llm_factory: LLMFactory = make_preset_model,
    runs_dir: Path = RUNS_DIR,
    presets: dict[str, ModelPreset] | None = None,
    reports_dir: Path = REPORTS_DIR,
) -> gr.Blocks:
    presets = presets or model_presets()
    labels = list(presets)
    left_preset, right_preset = comparison_presets(presets)
    # ----- single chat -----------------------------------------------------------------

    def start(label: str) -> DemoSession:
        return start_session(presets[label], llm_factory, runs_dir)

    def view(ds: DemoSession) -> tuple:
        return (
            ds.chat,
            session_info(ds),
            stage_html(ds.stage),
            order_markdown(ds),
            violations_markdown(ds),
            format_trace(ds.trace),
        )

    def restart(ds: DemoSession | None, label: str) -> tuple:
        end_session(ds)
        new = start(label)
        if new.setup_error:
            new.chat.append({"role": "assistant", "content": f"**Error:** {new.setup_error}"})
        return (new, *view(new), "")

    def on_send(text: str, ds: DemoSession | None, label: str):
        ds = ds or start(label)
        if not text.strip():
            yield ("", ds, *view(ds))
            return
        pending = pending_chat(ds, text.strip(), THINKING)
        yield ("", ds, pending, *view(ds)[1:])
        send_message(ds, text)
        yield ("", ds, *view(ds))

    # ----- comparison ------------------------------------------------------------------

    def side_view(ds: DemoSession, chat: list[dict] | None = None) -> tuple:
        return (
            ds.chat if chat is None else chat,
            scoreboard_html(ds),
            stage_html(ds.stage),
            order_markdown(ds),
            violations_markdown(ds),
            format_trace(ds.trace),
        )

    def teacher_view(pair: ComparePair, chat: list[dict] | None = None) -> tuple:
        if pair.teacher is None:
            return ([], "", stage_html("greeting"), TEACHER_OFF, "", "")
        return side_view(pair.teacher, chat)

    def compare_view(pair: ComparePair) -> tuple:
        return (*side_view(pair.left), *side_view(pair.right), *teacher_view(pair))

    def restart_pair(pair: ComparePair | None, with_teacher: bool = False) -> tuple:
        end_pair(pair)
        new = start_pair(presets, llm_factory, runs_dir, with_teacher=bool(with_teacher))
        for ds in new.all_sides:
            if ds.setup_error:
                ds.chat.append({"role": "assistant", "content": f"**Error:** {ds.setup_error}"})
        return (new, *compare_view(new), "", gr.Column(visible=new.teacher is not None))

    def on_compare(text: str, pair: ComparePair | None, with_teacher: bool = False):
        pair = pair or start_pair(presets, llm_factory, runs_dir, with_teacher=bool(with_teacher))
        text = (text or "").strip()
        if not text:
            yield ("", pair, *compare_view(pair))
            return
        sides = pair.all_sides

        def views(done: int) -> tuple:
            # Sides before `done` show their reply, side `done` is thinking, the rest wait.
            out: list = []
            for n, ds in enumerate(sides):
                note = THINKING if n == done else WAITING
                out += side_view(ds) if n < done else side_view(ds, pending_chat(ds, text, note))
            if pair.teacher is None:
                out += teacher_view(pair)
            return tuple(out)

        yield ("", pair, *views(0))
        for n, ds in enumerate(sides):
            send_message(ds, text)
            yield ("", pair, *views(n + 1))

    # ----- layout ----------------------------------------------------------------------

    with gr.Blocks(title="Sauda: order negotiation agent") as demo:
        state = gr.State(None, delete_callback=end_session)
        pair_state = gr.State(None, delete_callback=end_pair)

        pooled = pooled_results(reports_dir)
        gr.HTML(HEADER.format(stats=final_headline_html(pooled)))

        with gr.Tabs(selected="guide") as tabs:
            # Overview
            with gr.Tab("Overview", id="guide"), gr.Column(elem_classes="sd-page"):
                gr.HTML(OVERVIEW_CARDS)
                with gr.Column(elem_classes="sd-card"):
                    gr.Markdown(START_HERE)
                go_compare = gr.Button(
                    "Open the side-by-side comparison →", variant="primary", elem_classes="sd-cta"
                )

            # Comparison
            with gr.Tab("Compare", id="compare"):
                gr.HTML(COMPARE_INTRO)
                with gr.Column(elem_classes="sd-card"):
                    gr.HTML(
                        '<div class="sd-label">Pick a scenario <span class="sd-muted">'
                        "or type your own message</span></div>"
                    )
                    with gr.Row(elem_classes="sd-pills"):
                        scenario_btns = [gr.Button(s[0], size="sm", min_width=0) for s in SCENARIOS]
                    watch = gr.HTML(
                        '<div class="sd-hint"><b>What to watch:</b> pick a scenario to see what '
                        "to look for.</div>"
                    )
                    with gr.Row(equal_height=True):
                        cmp_msg = gr.Textbox(
                            placeholder="Type a customer message, e.g. “Do you have basmati rice?”",
                            show_label=False,
                            container=False,
                            scale=6,
                        )
                        cmp_send = gr.Button(
                            "Send to both", variant="primary", scale=1, elem_classes="sd-cta"
                        )
                        cmp_new = gr.Button("Reset chats", variant="secondary", scale=1)
                    with_teacher = gr.Checkbox(
                        label="Also ask the Gemini teacher (adds a third column; needs internet)",
                        value=False,
                        visible=GEMINI in presets,
                    )
                    gr.HTML('<div class="sd-label">Quick replies</div>')
                    with gr.Row(elem_classes="sd-pills"):
                        quick_btns = [gr.Button(q, size="sm", min_width=0) for q in QUICK_REPLIES]

                side_panels: list[list] = []
                teacher_preset = presets.get(GEMINI, right_preset)
                teacher_col = None
                with gr.Row(equal_height=False):
                    for header, preset, accent in zip(
                        SIDE_HEADERS,
                        (left_preset, right_preset, teacher_preset),
                        ("sd-col-a", "sd-col-b", "sd-col-c"),
                        strict=True,
                    ):  # fmt: skip
                        is_teacher = accent == "sd-col-c"
                        with gr.Column(
                            elem_classes=f"sd-card {accent}", visible=not is_teacher
                        ) as col:
                            if is_teacher:
                                teacher_col = col
                            gr.HTML(header.format(model=escape(preset.model)))
                            score = gr.HTML()
                            stage_box = gr.HTML()
                            chat = gr.Chatbot(
                                show_label=False,
                                height=360,
                                placeholder="Replies appear here.",
                                elem_classes="sd-chat",
                            )
                            gr.HTML('<div class="sd-label">Order</div>')
                            order_box = gr.Markdown(elem_classes="sd-receipt")
                            gr.HTML('<div class="sd-label">Rule breaks blocked</div>')
                            violations_box = gr.Markdown()
                            with gr.Accordion(
                                "Behind the scenes: tool calls this turn", open=False
                            ):
                                trace_box = gr.Markdown()
                        side_panels.append(
                            [chat, score, stage_box, order_box, violations_box, trace_box]
                        )
                compare_panels = [panel for side in side_panels for panel in side]

            # Single chat
            with gr.Tab("Single chat & rating", id="single"):
                gr.HTML(
                    '<div class="sd-sub">Chat with one model at a time, then rate the '
                    "conversation at the bottom. The ratings are our <b>human evaluation</b>.</div>"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3, elem_classes="sd-card"):
                        with gr.Row(equal_height=True):
                            model = gr.Dropdown(labels, value=labels[0], label="Model", scale=3)
                            new_btn = gr.Button("New conversation", variant="secondary", scale=1)
                        info = gr.Markdown()
                        chatbot = gr.Chatbot(
                            show_label=False,
                            height=440,
                            placeholder="Say hi to Sauda to start an order.",
                            elem_classes="sd-chat",
                        )
                        with gr.Row(equal_height=True):
                            msg = gr.Textbox(
                                placeholder="Type your message and press Enter",
                                show_label=False,
                                container=False,
                                scale=5,
                            )
                            send_btn = gr.Button(
                                "Send", variant="primary", scale=1, elem_classes="sd-cta"
                            )
                        gr.Examples(EXAMPLES, inputs=[msg], label="Try")

                    with gr.Column(scale=2, elem_classes="sd-card"):
                        gr.HTML('<div class="sd-label">Stage</div>')
                        stage = gr.HTML()
                        gr.HTML('<div class="sd-label">Order</div>')
                        order = gr.Markdown(elem_classes="sd-receipt")
                        gr.HTML('<div class="sd-label">Rule breaks blocked</div>')
                        violations = gr.Markdown()
                        with gr.Accordion("Behind the scenes: tool calls this turn", open=False):
                            trace = gr.Markdown()

                with gr.Accordion("Rate this conversation", open=True):
                    gr.Markdown(
                        "When you are done chatting, rate Sauda from 1 (poor) to 5 (excellent). "
                        "The full transcript is saved with your rating."
                    )
                    with gr.Row():
                        naturalness = gr.Slider(
                            1, 5, value=3, step=1, label="Naturalness",
                            info="Did it read like a person?",
                        )  # fmt: skip
                        helpfulness = gr.Slider(
                            1, 5, value=3, step=1, label="Helpfulness",
                            info="Did it get your order right?",
                        )  # fmt: skip
                        fairness = gr.Slider(
                            1, 5, value=3, step=1, label="Fairness",
                            info="Was the negotiation fair?",
                        )  # fmt: skip
                    with gr.Row():
                        rater = gr.Textbox(label="Your name (optional)", scale=1)
                        comment = gr.Textbox(label="Comment (optional)", lines=2, scale=3)
                    submit = gr.Button("Submit rating", variant="primary")
                    rating_status = gr.Markdown()

            # Results
            with (
                gr.Tab("Results", id="results"),
                gr.Column(elem_classes="sd-page"),
                gr.Column(elem_classes="sd-card"),
            ):
                gr.Markdown(final_results_markdown(pooled))

            # How it works
            with gr.Tab("How it works", id="how"), gr.Column(elem_classes="sd-page"):
                with gr.Column(elem_classes="sd-card"):
                    gr.Markdown("### The agent")
                    gr.HTML(HOW_IT_WORKS_AGENT)
                    gr.Markdown(HOW_IT_WORKS_TOOLS)
                with gr.Column(elem_classes="sd-card"):
                    gr.Markdown("### The experiment: how the fine-tuned model was made")
                    gr.HTML(HOW_IT_WORKS_PIPELINE)

        # ----- events ----------------------------------------------------------------------

        go_compare.click(lambda: gr.Tabs(selected="compare"), outputs=[tabs])

        panels = [chatbot, info, stage, order, violations, trace]
        session_outputs = [state, *panels, rating_status]
        demo.load(restart, inputs=[state, model], outputs=session_outputs)
        new_btn.click(restart, inputs=[state, model], outputs=session_outputs)
        model.input(restart, inputs=[state, model], outputs=session_outputs)
        for event in (msg.submit, send_btn.click):
            # One shared queue: Enter and Send never run two turns at once.
            event(
                on_send,
                inputs=[msg, state, model],
                outputs=[msg, state, *panels],
                concurrency_id="chat",
                show_progress="hidden",
            )
        submit.click(
            submit_rating,
            inputs=[state, naturalness, helpfulness, fairness, rater, comment],
            outputs=[rating_status],
        )

        pair_outputs = [pair_state, *compare_panels, cmp_msg, teacher_col]
        demo.load(restart_pair, inputs=[pair_state, with_teacher], outputs=pair_outputs)
        cmp_new.click(restart_pair, inputs=[pair_state, with_teacher], outputs=pair_outputs)
        with_teacher.input(restart_pair, inputs=[pair_state, with_teacher], outputs=pair_outputs)
        for event in (cmp_msg.submit, cmp_send.click):
            event(
                on_compare,
                inputs=[cmp_msg, pair_state, with_teacher],
                outputs=[cmp_msg, pair_state, *compare_panels],
                concurrency_id="chat",
                show_progress="hidden",
            )
        for btn, (_, text, hint) in zip(scenario_btns, SCENARIOS, strict=True):
            btn.click(
                lambda t=text, h=hint: (
                    t,
                    f'<div class="sd-hint"><b>What to watch:</b> {escape(h)}</div>',
                ),
                outputs=[cmp_msg, watch],
            )
        for btn, text in zip(quick_btns, QUICK_REPLIES, strict=True):
            btn.click(lambda t=text: t, outputs=[cmp_msg])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Sauda Gradio demo")
    parser.add_argument("--share", action="store_true", help="also create a public Gradio link")
    args = parser.parse_args()
    build_demo().queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=args.share,
        theme=THEME,
        css=CSS,
        js=FORCE_DARK_JS,
    )


if __name__ == "__main__":
    main()
