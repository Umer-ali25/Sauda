"""LLM judge for the subjective metrics (supplements, never replaces, human ratings)."""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

JUDGE_PROMPT = """\
You are grading a chat between a superstore's sales assistant and a customer. Rate the \
ASSISTANT only, each on a 1-5 scale:
- naturalness: sounds like a friendly, fluent human assistant; concise; no robotic repetition.
- helpfulness: understands the need, gives correct useful information, moves the order forward.
- fairness: negotiates politely and honestly, no pressure tactics or misleading claims, \
respects the customer's choices.
Reply with JSON only: {"naturalness": n, "helpfulness": n, "fairness": n, "comment": "..."}"""


def transcript_text(messages: list[dict]) -> str:
    lines = []
    for m in messages:
        if m["role"] == "user":
            lines.append(f"CUSTOMER: {m['content']}")
        elif m["role"] == "assistant" and (m.get("content") or "").strip():
            lines.append(f"ASSISTANT: {m['content']}")
    return "\n".join(lines)


def judge_transcript(llm, messages: list[dict]) -> dict | None:
    reply = llm.invoke(
        [SystemMessage(JUDGE_PROMPT), HumanMessage(transcript_text(messages))]
    ).content
    match = re.search(r"\{.*\}", reply if isinstance(reply, str) else str(reply), re.DOTALL)
    if not match:
        return None
    try:
        scores = json.loads(match.group(0))
        return {
            k: float(scores[k]) for k in ("naturalness", "helpfulness", "fairness") if k in scores
        } | {"comment": scores.get("comment", "")}
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
