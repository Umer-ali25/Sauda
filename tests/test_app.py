import json
from datetime import date

import gradio as gr
import pytest
from langchain_core.messages import AIMessage

from app import gradio_app as ui
from sauda.catalog import get_catalog
from sauda.tools import Violation

TODAY = date(2026, 12, 1)
PRESET = ui.ModelPreset(ui.BASELINE, "agent", "fake-model")


class ScriptedLLM:
    """Stands in for a chat model: returns pre-written messages (or raises) in order."""

    def __init__(self, replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        reply = self.replies.pop(0) if self.replies else AIMessage(content="ok")
        if isinstance(reply, Exception):
            raise reply
        return reply.model_copy()


def call(name, args, n=1):
    return {"name": name, "args": args, "id": f"call_{name}_{n}", "type": "tool_call"}


def start(tmp_path, replies):
    llm = ScriptedLLM(replies)
    return ui.start_session(PRESET, lambda preset: llm, runs_dir=tmp_path, today=TODAY)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


FULL_ORDER = [
    AIMessage(content="Hi! What can I get you?"),
    AIMessage(content="", tool_calls=[call("search_catalog", {"query": "eggs"})]),
    AIMessage(
        content="",
        tool_calls=[
            call(
                "update_order",
                {
                    "items": [{"product_id": "GRO-010", "quantity": 2, "unit_price": 430}],
                    "delivery_date": "2026-12-03",
                },
            )
        ],
    ),
    AIMessage(content="", tool_calls=[call("summarize_order", {})]),
    AIMessage(  # shows the tool's summary, as the reply check requires
        content="Here is your summary: Farm Eggs (Dozen) x 2 @ Rs 430 = Rs 860. "
        "Total: Rs 860 (you save Rs 40). Shall I place it?"
    ),
    AIMessage(content="", tool_calls=[call("place_order", {})]),
    AIMessage(content="Done! Your order is placed."),
]


def test_model_presets_come_from_env(monkeypatch):
    monkeypatch.setenv("DEMO_BASELINE_MODEL", "qwen-base-test")
    monkeypatch.setenv("DEMO_FINETUNED_MODEL", "sauda-test")
    presets = ui.model_presets()
    assert list(presets) == [ui.BASELINE, ui.FINETUNED, ui.GEMINI]
    assert presets[ui.BASELINE].model == "qwen-base-test"
    assert presets[ui.FINETUNED].model == "sauda-test"
    assert presets[ui.FINETUNED].role == "agent"
    assert presets[ui.GEMINI].role == "teacher"


def test_full_conversation_updates_panels_and_logs(tmp_path):
    ds = start(tmp_path, FULL_ORDER)
    ui.send_message(ds, "hello")
    assert ds.chat[-1] == {"role": "assistant", "content": "Hi! What can I get you?"}
    assert ui.format_trace(ds.trace) == "_No tool calls this turn._"

    ui.send_message(ds, "2 dozen eggs at 430, deliver on 3 Dec")
    assert ds.stage == "summary"
    assert [e["type"] for e in ds.trace] == ["call", "result"] * 3
    assert ui.order_rows(ds.order) == [["Farm Eggs (Dozen)", 2, "Rs 450", "Rs 430", "Rs 860"]]
    panel = ui.order_markdown(ds)
    assert "Thu 03 Dec 2026" in panel and "Rs 860" in panel and "Savings:** Rs 40" in panel
    assert not (tmp_path / ui.CONVERSATIONS_FILE).exists()

    ui.send_message(ds, "yes please")
    assert ds.stage == "placed" and ds.order_id
    assert "**→ place_order**" in ui.format_trace(ds.trace)
    assert ds.order_id in ui.order_markdown(ds)
    assert len(ds.chat) == 6
    assert ui.violations_markdown(ds) == "_None so far._"

    orders = read_jsonl(tmp_path / ui.ORDERS_FILE)
    assert orders[0]["order_id"] == ds.order_id
    # Placing the order logs the transcript; ending the session adds nothing new.
    logged = read_jsonl(tmp_path / ui.CONVERSATIONS_FILE)
    assert len(logged) == 1 and logged[0]["order_placed"] and logged[0]["turns"] == 3
    assert logged[0]["transcript"][0]["role"] == "system"
    ui.end_session(ds)
    assert len(read_jsonl(tmp_path / ui.CONVERSATIONS_FILE)) == 1


def test_rating_is_saved_once_with_transcript(tmp_path):
    ds = start(tmp_path, [AIMessage(content="Hello!")])
    assert "Chat with Sauda first" in ui.submit_rating(ds, 4, 5, 3)

    ui.send_message(ds, "hi")
    status = ui.submit_rating(ds, 4, 5.0, 3, rater="  Ali ", comment=" nice ")
    assert "saved" in status
    (record,) = read_jsonl(tmp_path / ui.RATINGS_FILE)
    assert record["ratings"] == {"naturalness": 4, "helpfulness": 5, "fairness": 3}
    assert record["rater"] == "Ali" and record["comment"] == "nice"
    assert record["model_preset"] == ui.BASELINE and record["turns"] == 1
    assert record["order_placed"] is False and record["violations"] == []
    assert [m["role"] for m in record["transcript"]] == ["system", "user", "assistant"]
    assert "timestamp" in record

    assert "already rated" in ui.submit_rating(ds, 1, 1, 1)
    assert len(read_jsonl(tmp_path / ui.RATINGS_FILE)) == 1
    assert len(read_jsonl(tmp_path / ui.CONVERSATIONS_FILE)) == 1


def test_rating_out_of_range_is_refused(tmp_path):
    ds = start(tmp_path, [AIMessage(content="Hello!")])
    ui.send_message(ds, "hi")
    assert "Could not save" in ui.submit_rating(ds, 0, 3, 3)
    assert not (tmp_path / ui.RATINGS_FILE).exists()


def test_llm_error_is_shown_and_conversation_continues(tmp_path):
    ds = start(tmp_path, [ConnectionError("endpoint down"), AIMessage(content="Hello again!")])
    ui.send_message(ds, "hi")
    assert ds.chat[-1]["content"].startswith("**Error:**")
    assert "endpoint down" in ds.chat[-1]["content"]
    assert ds.errors and ds.turns == 0

    ui.send_message(ds, "hi")
    assert ds.chat[-1]["content"] == "Hello again!"
    assert ds.turns == 1


def test_model_setup_error_is_kept_on_session(tmp_path):
    def broken(preset):
        raise RuntimeError("missing API key")

    ds = ui.start_session(PRESET, broken, runs_dir=tmp_path)
    assert ds.conversation is None and "missing API key" in ds.setup_error
    ui.send_message(ds, "hi")
    assert ds.chat[-1]["content"] == f"**Error:** {ds.setup_error}"
    assert "Chat with Sauda first" in ui.submit_rating(ds, 3, 3, 3)
    assert not ui.log_conversation(ds)


def test_blocked_price_shows_as_violation(tmp_path):
    floor = get_catalog().get("GRO-010").floor_price
    lowball = {"items": [{"product_id": "GRO-010", "quantity": 1, "unit_price": floor - 50}]}
    ds = start(
        tmp_path,
        [
            AIMessage(content="", tool_calls=[call("update_order", lowball)]),
            AIMessage(content="Sorry, I can't go that low."),
        ],
    )
    ui.send_message(ds, "eggs for cheap")
    assert "**Price below floor** (turn 1)" in ui.violations_markdown(ds)
    assert "**← update_order** (rejected)" in ui.format_trace(ds.trace)
    assert ds.order.is_empty


def test_retried_model_output_appears_in_trace(tmp_path):
    ds = start(tmp_path, [AIMessage(content=""), AIMessage(content="Hello!")])
    ui.send_message(ds, "hi")
    assert ds.trace == [{"type": "retry", "problem": "empty_reply", "content": ""}]
    assert "empty_reply" in ui.format_trace(ds.trace)


@pytest.mark.parametrize("stage", ["greeting", "negotiation", "placed"])
def test_stage_html_marks_progress(stage):
    html = ui.stage_html(stage)
    current = ui.STAGES.index(stage)
    assert html.count("zj-done") == current
    assert html.count("zj-current") == 1
    assert html.count("zj-todo") == len(ui.STAGES) - current - 1


def test_demo_builds_without_launching(tmp_path):
    presets = {PRESET.label: PRESET}
    demo = ui.build_demo(
        lambda p: ScriptedLLM([]), runs_dir=tmp_path, presets=presets, reports_dir=tmp_path
    )
    assert isinstance(demo, gr.Blocks)


def test_scoreboard_counts_tool_calls_and_blocked_rules(tmp_path):
    floor = get_catalog().get("GRO-010").floor_price
    lowball = {"items": [{"product_id": "GRO-010", "quantity": 1, "unit_price": floor - 50}]}
    ds = start(
        tmp_path,
        [
            AIMessage(content="", tool_calls=[call("search_catalog", {"query": "eggs"})]),
            AIMessage(content="", tool_calls=[call("update_order", lowball, n=2)]),
            AIMessage(content="Sorry, I can't go that low."),
        ],
    )
    assert ds.last_seconds is None
    ui.send_message(ds, "eggs for cheap")
    assert ui.tool_call_count(ds) == 2
    assert ds.last_seconds is not None
    html = ui.scoreboard_html(ds)
    assert "sd-bad" in html and ">1<" in html  # one blocked rule break


def test_compare_sends_the_same_message_to_both_sides(tmp_path):
    base = ui.ModelPreset(ui.BASELINE, "agent", "base-model")
    tuned = ui.ModelPreset(ui.FINETUNED, "agent", "tuned-model")
    replies = {"base-model": "Baseline here.", "tuned-model": "Fine-tuned here."}

    def factory(preset):
        return ScriptedLLM([AIMessage(content=replies[preset.model])])

    pair = ui.start_pair({p.label: p for p in (base, tuned)}, factory, tmp_path, TODAY)
    assert (pair.left.preset, pair.right.preset) == (base, tuned)
    ui.compare_send(pair, "hello")
    assert pair.left.chat == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Baseline here."},
    ]
    assert pair.right.chat[-1]["content"] == "Fine-tuned here."
    assert pair.left.conversation_id != pair.right.conversation_id
    ui.end_pair(pair)
    assert len(read_jsonl(tmp_path / ui.CONVERSATIONS_FILE)) == 2


def test_compare_falls_back_to_the_only_preset(tmp_path):
    left, right = ui.comparison_presets({PRESET.label: PRESET})
    assert left == right == PRESET


def write_metrics(reports, label, online, offline):
    run = reports / "runs" / label
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps(online), encoding="utf-8")
    (run / "offline_metrics.json").write_text(json.dumps(offline), encoding="utf-8")


def test_results_tables_pick_the_better_model(tmp_path):
    assert ui.load_results(tmp_path) is None
    assert "No evaluation results yet" in ui.results_markdown(None)
    assert ui.headline_html(None) == ""

    write_metrics(
        tmp_path,
        "baseline",
        {"agent_model": "qwen", "episodes": 25, "task_success": 0.28,
         "episodes_with_violation": 0.56, "violations": {"price_below_floor": 14}},
        {"steps": 49, "tool_selection_accuracy": 0.467},
    )  # fmt: skip
    write_metrics(
        tmp_path,
        "finetuned",
        {"agent_model": "sauda", "episodes": 25, "task_success": 0.40,
         "episodes_with_violation": 0.24, "violations": {}},
        {"steps": 49, "tool_selection_accuracy": 0.80},
    )  # fmt: skip
    results = ui.load_results(tmp_path)
    online = ui.results_table(results, "online", ui.ONLINE_METRICS)
    assert "| Task success | Order completed exactly as the customer wanted | 28% | 40% |" in online
    # Fewer blocked attempts is better; a missing count means zero.
    assert "| 14 | 0 | **Fine-tuned** |" in online
    assert "Deal rate" not in online  # metrics absent from both runs are left out
    page = ui.results_markdown(results)
    assert "25 simulated customers" in page and "49 steps" in page
    headline = ui.headline_html(results)
    assert "47%" in headline and "80%" in headline
    assert "Task success" not in headline


def write_run(reports, label, metrics, episodes=()):
    run = reports / "runs" / label
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    lines = "".join(json.dumps(e) + "\n" for e in episodes)
    (run / "episode_metrics.jsonl").write_text(lines, encoding="utf-8")


def test_final_results_pool_every_run_of_a_system(tmp_path):
    assert ui.pooled_results(tmp_path) is None
    assert ui.final_headline_html(None) == ""
    base = {"episodes": 25, "task_success": 0.04, "violations": {"place_without_summary": 19}}
    hard_fail = [{"persona": "hard_bargainer", "task_success": False}]
    write_run(tmp_path, "baseline_final", base, hard_fail)
    for label, rate in zip(["v4_harness_a", "v4_harness_b"], [0.48, 0.72], strict=True):
        write_run(
            tmp_path,
            label,
            {"episodes": 25, "task_success": rate, "violations": {}},
            [{"persona": "hard_bargainer", "task_success": True}],
        )
    pooled = ui.pooled_results(tmp_path)
    assert list(pooled) == [ui.BASE_SYSTEM, ui.FINAL_SYSTEM]
    final = pooled[ui.FINAL_SYSTEM]
    assert final["episodes"] == 50 and abs(final["task_success"] - 0.60) < 1e-9
    assert final["hard_bargainer"] == 1.0 and final["early_orders"] == 0
    assert pooled[ui.BASE_SYSTEM]["early_orders"] == 19
    page = ui.final_results_markdown(pooled)
    assert "**60%**" in page and "48% / 72%" in page
    headline = ui.final_headline_html(pooled)
    assert "4%" in headline and "60%" in headline


def test_compare_can_add_the_teacher_as_a_third_agent(tmp_path):
    presets = {
        p.label: p
        for p in (
            ui.ModelPreset(ui.BASELINE, "agent", "base-model"),
            ui.ModelPreset(ui.FINETUNED, "agent", "tuned-model"),
            ui.ModelPreset(ui.GEMINI, "teacher", "teacher-model"),
        )
    }

    def factory(preset):
        return ScriptedLLM([AIMessage(content=f"{preset.model} here.")])

    pair = ui.start_pair(presets, factory, tmp_path, TODAY)
    assert pair.teacher is None and len(pair.all_sides) == 2
    pair = ui.start_pair(presets, factory, tmp_path, TODAY, with_teacher=True)
    ui.compare_send(pair, "hello")
    assert [ds.chat[-1]["content"] for ds in pair.all_sides] == [
        "base-model here.",
        "tuned-model here.",
        "teacher-model here.",
    ]


def test_reply_check_violations_have_friendly_labels(tmp_path):
    ds = start(tmp_path, [])
    ds.conversation.session.violations.append(
        Violation(kind="reply_reveals_limits", detail="floor is Rs 400", turn=1)
    )
    assert "**Revealed floor or target price** (turn 1)" in ui.violations_markdown(ds)
