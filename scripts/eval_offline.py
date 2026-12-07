"""Offline (teacher-forced) evaluation on the held-out test split.

For every assistant step in data/processed/test.jsonl, the agent model (AGENT_* env) sees
the gold conversation so far and predicts the next step. We compare its action (which tool,
or a text reply) and the key tool arguments with the gold step.

    uv run python scripts/eval_offline.py --label baseline
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import AIMessage
from openai import OpenAI

from sauda.agent.graph import repair_tool_calls
from sauda.config import DATA_DIR, REPORTS_DIR, get_settings
from sauda.data_format import read_jsonl
from sauda.tools import TOOL_SCHEMAS


def training_to_openai(messages: list[dict]) -> list[dict]:
    """Rebuild OpenAI request messages (with tool-call IDs) from training records."""
    out, pending, counter = [], [], 0
    for m in messages:
        if m["role"] == "assistant":
            msg = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                msg["tool_calls"] = []
                for c in m["tool_calls"]:
                    counter += 1
                    call_id = f"call_{counter}"
                    pending.append(call_id)
                    msg["tool_calls"].append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": c["function"]["name"],
                                "arguments": json.dumps(c["function"]["arguments"]),
                            },
                        }
                    )
            out.append(msg)
        elif m["role"] == "tool":
            call_id = pending.pop(0) if pending else f"call_{counter}"
            out.append({"role": "tool", "tool_call_id": call_id, "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _items_key(args: dict, with_price: bool) -> set:
    items = args.get("items") or []
    key = set()
    for i in items if isinstance(items, list) else []:
        if not isinstance(i, dict):
            continue
        price = i.get("unit_price")
        key.add(
            (
                str(i.get("product_id", "")).upper(),
                _num(i.get("quantity")),
                _num(price) if with_price and price is not None else None,
            )
        )
    return key


def _num(v):
    try:
        return round(float(v))
    except (TypeError, ValueError):
        return v


def args_match(name: str, gold: dict, pred: dict) -> bool:
    if name == "search_catalog":
        return True  # wording of a search query is free
    if name == "check_stock":
        return str(gold.get("product_id", "")).upper() == str(
            pred.get("product_id", "")
        ).upper() and _num(gold.get("quantity", 1)) == _num(pred.get("quantity", 1))
    if name == "calculate_price":
        return _items_key(gold, False) == _items_key(pred, False)
    if name == "update_order":
        return _items_key(gold, True) == _items_key(pred, True) and (
            gold.get("delivery_date") == pred.get("delivery_date")
        )
    return True  # summarize_order / place_order take no arguments


def update_slots(gold: dict, pred: dict) -> tuple[int, int]:
    """Slot-level accuracy for update_order: product, quantity, price per item, plus date."""
    total = correct = 0
    pred_items = {
        str(i.get("product_id", "")).upper(): i
        for i in (pred.get("items") or [])
        if isinstance(i, dict)
    }
    for g in gold.get("items") or []:
        pid = str(g.get("product_id", "")).upper()
        p = pred_items.get(pid)
        total += 3 if g.get("unit_price") is not None else 2
        if p is None:
            continue
        correct += 1
        correct += _num(g.get("quantity")) == _num(p.get("quantity"))
        if g.get("unit_price") is not None:
            correct += _num(g.get("unit_price")) == _num(p.get("unit_price"))
    if gold.get("delivery_date"):
        total += 1
        correct += gold.get("delivery_date") == pred.get("delivery_date")
    return total, correct


def predict(client: OpenAI, model: str, context: list[dict]) -> tuple[str, dict, bool]:
    """Return (action, args, parse_ok) where action is 'text' or 'tool:<name>'."""
    resp = client.chat.completions.create(
        model=model, messages=context, tools=TOOL_SCHEMAS, temperature=0.0, max_tokens=512
    )
    msg = resp.choices[0].message
    if msg.tool_calls:
        call = msg.tool_calls[0]
        try:
            args = json.loads(call.function.arguments or "{}")
            return f"tool:{call.function.name}", args if isinstance(args, dict) else {}, True
        except json.JSONDecodeError:
            return f"tool:{call.function.name}", {}, False
    repaired = repair_tool_calls(AIMessage(content=msg.content or ""))
    if repaired.tool_calls:
        c = repaired.tool_calls[0]
        return f"tool:{c['name']}", c["args"], True
    if "<tool_call>" in (msg.content or ""):
        return "malformed", {}, False
    return "text", {}, True


def evaluate_record(client, model, record) -> list[dict]:
    msgs = record["messages"]
    steps = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        context = training_to_openai(msgs[:i])
        gold_calls = m.get("tool_calls") or []
        gold_action = f"tool:{gold_calls[0]['function']['name']}" if gold_calls else "text"
        gold_args = gold_calls[0]["function"]["arguments"] if gold_calls else {}
        try:
            action, args, parse_ok = predict(client, model, context)
        except Exception as exc:  # count API errors as wrong predictions
            action, args, parse_ok = f"error:{type(exc).__name__}", {}, False
        step = {
            "scenario_id": record["meta"].get("scenario_id"),
            "step": i,
            "gold": gold_action,
            "pred": action,
            "parse_ok": parse_ok,
            "action_correct": action == gold_action,
        }
        if gold_calls and action == gold_action:
            name = gold_action.split(":", 1)[1]
            step["args_correct"] = args_match(name, gold_args, args)
            if name == "update_order":
                step["slots"] = update_slots(gold_args, args)
        steps.append(step)
    return steps


def summarize(steps: list[dict]) -> dict:
    def rate(a, b):
        return round(a / b, 4) if b else None

    tool_steps = [s for s in steps if s["gold"].startswith("tool:")]
    text_steps = [s for s in steps if s["gold"] == "text"]
    matched = [s for s in tool_steps if s["action_correct"]]
    slots = [s["slots"] for s in steps if "slots" in s]
    return {
        "steps": len(steps),
        "action_accuracy": rate(sum(s["action_correct"] for s in steps), len(steps)),
        "tool_selection_accuracy": rate(len(matched), len(tool_steps)),
        "tool_call_accuracy": rate(
            sum(s.get("args_correct", False) for s in tool_steps), len(tool_steps)
        ),  # fmt: skip
        "text_step_accuracy": rate(sum(s["action_correct"] for s in text_steps), len(text_steps)),
        "update_slot_accuracy": rate(sum(c for _, c in slots), sum(t for t, _ in slots)),
        "parse_failure_rate": rate(sum(not s["parse_ok"] for s in steps), len(steps)),
        "premature_place_order": sum(
            1 for s in steps if s["pred"] == "tool:place_order" and s["gold"] != "tool:place_order"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    cfg = get_settings().llm("agent")
    client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, max_retries=6, timeout=180)
    records = [
        r
        for r in read_jsonl(DATA_DIR / "processed" / f"{args.split}.jsonl")
        if r["meta"].get("source") == "selfplay"
    ][: args.max_records]
    print(f"[{args.label}] offline eval of {cfg.model} on {len(records)} conversations")

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(lambda r: evaluate_record(client, cfg.model, r), records))
    steps = [s for r in results for s in r]

    out = args.out or REPORTS_DIR / "runs" / args.label
    out.mkdir(parents=True, exist_ok=True)
    summary = {"label": args.label, "agent_model": cfg.model, **summarize(steps)}
    (out / "offline_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "offline_steps.jsonl").write_text(
        "\n".join(json.dumps(s) for s in steps) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
