"""Training-record format shared by data generation, dataset building and fine-tuning.

One JSONL line = one conversation:

    {
      "messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "",
         "tool_calls": [{"type": "function",
                         "function": {"name": "search_catalog", "arguments": {"query": "eggs"}}}]},
        {"role": "tool", "name": "search_catalog", "content": "{...json...}"},
        {"role": "assistant", "content": "We have ..."}
      ],
      "tools": [...TOOL_SCHEMAS...],   # [] for negotiation-only (CraigslistBargains) records
      "meta": {"source": "selfplay" | "craigslist", ...}
    }

`arguments` is a dict (not a JSON string) because the Qwen2.5 chat template serializes it
itself. Load these files with plain `json`, not `datasets.load_dataset`: the heterogeneous
argument dicts do not fit a single Arrow schema.
"""

import json
from pathlib import Path

from sauda.tools import TOOL_SCHEMAS


def to_training_record(openai_messages: list[dict], meta: dict, with_tools: bool = True) -> dict:
    messages = []
    for m in openai_messages:
        role = m["role"]
        if role == "assistant":
            out = {"role": "assistant", "content": m.get("content") or ""}
            calls = m.get("tool_calls") or []
            if calls:
                out["tool_calls"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": c["function"]["name"],
                            "arguments": _as_dict(c["function"]["arguments"]),
                        },
                    }
                    for c in calls
                ]
            messages.append(out)
        elif role == "tool":
            messages.append({"role": "tool", "name": m.get("name", ""), "content": m["content"]})
        else:
            messages.append({"role": role, "content": m["content"]})
    return {"messages": messages, "tools": TOOL_SCHEMAS if with_tools else [], "meta": meta}


def _as_dict(arguments) -> dict:
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
