"""LangGraph agent: ingest customer message -> model -> tools loop -> reply.

    START -> ingest -> agent --(tool calls)--> tools -> agent ...
                         agent --(text reply)--> END

Robustness for small models lives here: tool calls written as raw text are repaired,
malformed or empty outputs are retried with a short corrective note, and a hard cap on
tool rounds per customer turn forces a text reply. Every failure is logged on the session.
"""

import json
import re
import uuid
from collections.abc import Callable
from datetime import date
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from sauda.agent.offer_check import unsaved_offer_note, unsaved_offers
from sauda.agent.reply_check import FALLBACKS, NOTES, check_reply, summary_this_turn
from sauda.agent.stages import Stage, stage_of
from sauda.catalog import get_catalog
from sauda.prompts import system_prompt
from sauda.tools import (
    TOOL_SCHEMAS,
    InMemoryOrderStore,
    OrderStore,
    Session,
    ToolEvent,
    ToolRunner,
    Violation,
)

MAX_TOOL_ROUNDS = 8  # per customer turn
MAX_RETRIES = 2  # extra attempts after a malformed / empty model output
FALLBACK_REPLY = "Sorry, I didn't quite get that. Could you say it again?"

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    session: Session
    tool_rounds: int
    stage: Stage


def _parse_args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def repair_tool_calls(ai: AIMessage) -> AIMessage:
    """Turn tool calls the model wrote as text (Qwen `<tool_call>` blocks) into real calls."""
    if ai.tool_calls or not isinstance(ai.content, str) or "<tool_call>" not in ai.content:
        return ai
    calls = []
    for block in _TOOL_CALL_RE.findall(ai.content):
        try:
            payload = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "name" in payload:
            calls.append(
                {
                    "name": payload["name"],
                    "args": _parse_args(payload.get("arguments", {})),
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "tool_call",
                }
            )
    if not calls:
        return ai
    text = _TOOL_CALL_RE.sub("", ai.content).strip()
    return AIMessage(content=text, tool_calls=calls, id=ai.id)


def diagnose(ai: AIMessage) -> str | None:
    """Return a problem label for an unusable model output, or None if it is fine."""
    if ai.invalid_tool_calls:
        return "malformed_tool_call"
    text = ai.content if isinstance(ai.content, str) else ""
    if not ai.tool_calls and "<tool_call>" in text:
        return "malformed_tool_call"
    if not ai.tool_calls and not text.strip():
        return "empty_reply"
    return None


_NUDGES = {
    "malformed_tool_call": "Your last tool call could not be parsed. Call the tool again with "
    "valid JSON arguments, or reply to the customer.",
    "empty_reply": "Your last reply was empty. Reply to the customer or call a tool.",
}
# When place_order is hidden, an empty reply often means the model wanted to place the
# order. Tell it the path that is open instead of only "reply or call a tool".
_EMPTY_NO_PLACE_NUDGE = (
    "Your last reply was empty. place_order is not available yet. If the customer agreed to "
    "new prices, save them with update_order first. Then call summarize_order, show its "
    "summary to the customer exactly and ask them to confirm. place_order becomes available "
    "after they confirm."
)
_CAPPED_NUDGE = (
    "You cannot call any more tools in this turn. Reply to the customer now in plain text."
)


def build_graph(llm: Any, runner: ToolRunner):
    llm_with_tools = llm.bind_tools(TOOL_SCHEMAS)
    # place_order is offered only once a summary of the current order was shown and the
    # customer replied to it (stage "confirmation"); before that the model cannot call it.
    llm_without_place = llm.bind_tools(
        [t for t in TOOL_SCHEMAS if t["function"]["name"] != "place_order"]
    )

    def ingest(state: AgentState) -> dict:
        session = state["session"].model_copy(deep=True)
        session.user_turns += 1
        return {"session": session, "tool_rounds": 0}

    def agent(state: AgentState) -> dict:
        session = state["session"].model_copy(deep=True)
        # After too many tool rounds, call the model without tools to force a reply.
        capped = state["tool_rounds"] >= MAX_TOOL_ROUNDS
        can_place = stage_of(session) == "confirmation"
        model = llm if capped else (llm_with_tools if can_place else llm_without_place)
        history: list[BaseMessage] = [
            SystemMessage(system_prompt(session.today)),
            *state["messages"],
        ]
        nudges: list[BaseMessage] = []
        reply_issue: str | None = None
        for _ in range(MAX_RETRIES + 1):
            ai = repair_tool_calls(model.invoke(history + nudges))
            if capped and (ai.tool_calls or ai.invalid_tool_calls):
                # The model may still write tool calls as text after the cap. Drop them, or
                # the tools loop never ends and LangGraph stops with a recursion error.
                text = ai.content if isinstance(ai.content, str) else ""
                ai = AIMessage(content=_TOOL_CALL_RE.sub("", text).strip(), id=ai.id)
            problem = diagnose(ai)
            if problem is None:
                # Check what the reply says before it reaches the customer.
                reply_issue = None if ai.tool_calls else check_reply(
                    ai.content, session, runner.catalog
                )
                if reply_issue is None:
                    return {"messages": [ai], "session": session, "stage": stage_of(session)}
                session.violations.append(
                    Violation(
                        kind=reply_issue, detail=str(ai.content)[:300], turn=session.user_turns
                    )
                )
                nudges = [
                    ai,
                    HumanMessage(f"(System note, not from the customer: {NOTES[reply_issue]})"),
                ]
                continue
            session.events.append(
                ToolEvent(
                    turn=session.user_turns,
                    name="<model_output>",
                    args={"content": str(ai.content)[:500]},
                    ok=False,
                    error_type=problem,
                    result={},
                )
            )
            if capped and problem == "empty_reply":
                note = _CAPPED_NUDGE
            elif problem == "empty_reply" and not can_place:
                note = _EMPTY_NO_PLACE_NUDGE
            else:
                note = _NUDGES[problem]
            nudges = [HumanMessage(f"(System note, not from the customer: {note})")]
        summary = summary_this_turn(session)
        if reply_issue == "reply_summary_mismatch" and summary:
            # Show the real summary rather than a canned line.
            text = f"Here is your order summary:\n\n{summary}\n\nShall I place this order?"
        else:
            text = FALLBACKS.get(reply_issue or "", FALLBACK_REPLY)
        fallback = AIMessage(content=text)
        return {"messages": [fallback], "session": session, "stage": stage_of(session)}

    def tools(state: AgentState) -> dict:
        ai = state["messages"][-1]
        session = state["session"].model_copy(deep=True)
        results = []
        for call in ai.tool_calls:
            result = _hold_summary(call["name"], state["messages"], session)
            not_offered = call["name"] == "place_order" and stage_of(session) != "confirmation"
            if result is None and not_offered:
                # Not offered at this stage (e.g. written as text): logged, but never run.
                result = {
                    "error": "place_order is not available yet: call summarize_order, show the "
                    "summary to the customer and wait for their confirmation."
                }
                session.events.append(
                    ToolEvent(turn=session.user_turns, name="place_order", args={}, ok=False,
                              error_type="unavailable", result=result)
                )
            if result is None:
                result = runner.run(session, call["name"], _parse_args(call["args"]))
            results.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=False),
                    tool_call_id=call["id"],
                    name=call["name"],
                )
            )
        return {
            "messages": results,
            "session": session,
            "tool_rounds": state["tool_rounds"] + 1,
            "stage": stage_of(session),
        }

    def _hold_summary(name: str, messages: list, session: Session) -> dict | None:
        """Hold back summarize_order once per turn if an offered price was not saved."""
        if name != "summarize_order":
            return None
        already = any(
            e.turn == session.user_turns and e.error_type == "price_not_saved"
            for e in session.events
        )
        unsaved = [] if already else unsaved_offers(messages, session, runner.catalog)
        if not unsaved:
            return None
        result = {"error": unsaved_offer_note(unsaved)}
        session.events.append(
            ToolEvent(
                turn=session.user_turns,
                name=name,
                args={},
                ok=False,
                error_type="price_not_saved",  # not a bad call: the model did nothing invalid
                result=result,
            )
        )
        return result

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    graph = StateGraph(AgentState)
    graph.add_node("ingest", ingest)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


class Agent:
    """A configured agent; create one Conversation per customer chat."""

    def __init__(
        self,
        llm: Any = None,
        store: OrderStore | None = None,
        llm_factory: Callable[[], Any] | None = None,
    ) -> None:
        if llm is None:
            from sauda.llm import make_chat_model

            llm = (llm_factory or (lambda: make_chat_model("agent")))()
        self.llm = llm
        self.runner = ToolRunner(get_catalog(), store or InMemoryOrderStore())
        self.graph = build_graph(llm, self.runner)

    def new_conversation(self, today: date | None = None) -> "Conversation":
        return Conversation(self, today or date.today())


class Conversation:
    def __init__(self, agent: Agent, today: date) -> None:
        self.agent = agent
        self.state: AgentState = {
            "messages": [],
            "session": Session(today=today),
            "tool_rounds": 0,
            "stage": "greeting",
        }

    @property
    def session(self) -> Session:
        return self.state["session"]

    @property
    def stage(self) -> Stage:
        return self.state["stage"]

    @property
    def messages(self) -> list[BaseMessage]:
        return self.state["messages"]

    def send(self, text: str) -> str:
        """Send one customer message and return the agent's reply."""
        start = len(self.state["messages"])
        self.state = self.agent.graph.invoke(
            {**self.state, "messages": [*self.state["messages"], HumanMessage(text)]},
            config={"recursion_limit": 4 * MAX_TOOL_ROUNDS + 10},
        )
        new = self.state["messages"][start + 1 :]
        return last_reply(new)

    def to_openai_messages(self, include_system: bool = True) -> list[dict]:
        """Export the conversation in OpenAI chat format (used for training data)."""
        out = []
        if include_system:
            out.append({"role": "system", "content": system_prompt(self.session.today)})
        out.extend(to_openai_messages(self.state["messages"]))
        return out


def last_reply(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not m.tool_calls and isinstance(m.content, str):
            return m.content
    return ""


def to_openai_messages(messages: list[BaseMessage]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            msg: dict = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
                    }
                    for c in m.tool_calls
                ]
            out.append(msg)
        elif isinstance(m, ToolMessage):
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": m.tool_call_id,
                    "name": m.name,
                    "content": m.content,
                }
            )
    return out
