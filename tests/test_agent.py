from datetime import date

from langchain_core.messages import AIMessage

from sauda.agent import Agent
from sauda.agent.graph import FALLBACK_REPLY, MAX_TOOL_ROUNDS, repair_tool_calls

TODAY = date(2026, 12, 1)


class ScriptedLLM:
    """Stands in for a chat model: returns pre-written messages in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        reply = self.replies.pop(0) if self.replies else AIMessage(content="ok")
        return reply.model_copy() if isinstance(reply, AIMessage) else reply


def call(name, args, n=1):
    return {"name": name, "args": args, "id": f"call_{name}_{n}", "type": "tool_call"}


def test_full_conversation_places_order():
    llm = ScriptedLLM(
        [
            AIMessage(content="Hi! What can I get you?"),
            AIMessage(content="", tool_calls=[call("search_catalog", {"query": "eggs"})]),
            AIMessage(
                content="",
                tool_calls=[
                    call(
                        "update_order",
                        {
                            "items": [{"product_id": "GRO-010", "quantity": 2}],
                            "delivery_date": "2026-12-03",
                        },
                    )
                ],
            ),
            AIMessage(content="", tool_calls=[call("summarize_order", {})]),
            # The reply must show the tool's summary (items and total); see reply_check.
            AIMessage(
                content="Here is your summary: Farm Eggs (Dozen) x 2 @ Rs 450 = Rs 900. "
                "Total: Rs 900. Shall I place it?"
            ),
            AIMessage(content="", tool_calls=[call("place_order", {})]),
            AIMessage(content="Done! Your order ID is ready."),
        ]
    )
    convo = Agent(llm=llm).new_conversation(TODAY)
    assert convo.send("hello") == "Hi! What can I get you?"
    assert convo.stage == "greeting"
    assert "summary" in convo.send("2 dozen eggs, deliver on 3 Dec")
    assert convo.stage == "summary"
    assert convo.send("yes please") == "Done! Your order ID is ready."
    assert convo.stage == "placed"
    assert convo.session.placed_order_id and convo.session.violations == []

    exported = convo.to_openai_messages()
    roles = [m["role"] for m in exported]
    assert roles[0] == "system" and roles.count("user") == 3 and "tool" in roles
    assert exported[2]["role"] == "assistant"


def test_text_tool_calls_are_repaired():
    ai = AIMessage(
        content='Let me check.\n<tool_call>\n{"name": "check_stock", "arguments": '
        '{"product_id": "GRO-010", "quantity": 3}}\n</tool_call>'
    )
    fixed = repair_tool_calls(ai)
    assert fixed.content == "Let me check."
    assert fixed.tool_calls[0]["name"] == "check_stock"
    assert fixed.tool_calls[0]["args"]["quantity"] == 3


def test_malformed_outputs_are_retried_then_fall_back():
    broken = AIMessage(content="<tool_call>{not json</tool_call>")
    llm = ScriptedLLM([broken, broken, broken])
    convo = Agent(llm=llm).new_conversation(TODAY)
    assert convo.send("hi") == FALLBACK_REPLY
    errors = [e.error_type for e in convo.session.events]
    assert errors == ["malformed_tool_call"] * 3


def test_retry_recovers_after_one_bad_output():
    llm = ScriptedLLM([AIMessage(content=""), AIMessage(content="Hello!")])
    convo = Agent(llm=llm).new_conversation(TODAY)
    assert convo.send("hi") == "Hello!"
    assert [e.error_type for e in convo.session.events] == ["empty_reply"]


def test_empty_reply_before_confirmation_gets_the_path_to_placing():
    seen = []

    class Recording(ScriptedLLM):
        def invoke(self, messages):
            seen.append(messages)
            return super().invoke(messages)

    llm = Recording([AIMessage(content=""), AIMessage(content="Let me prepare the summary.")])
    convo = Agent(llm=llm).new_conversation(TODAY)
    assert convo.send("just place the order") == "Let me prepare the summary."
    note = seen[1][-1].content
    assert "place_order is not available yet" in note
    assert "summarize_order" in note and "update_order" in note


def test_tool_rounds_are_capped():
    looping = AIMessage(content="", tool_calls=[call("search_catalog", {"query": "tea"})])
    llm = ScriptedLLM([looping] * MAX_TOOL_ROUNDS + [AIMessage(content="Here are some teas.")])
    convo = Agent(llm=llm).new_conversation(TODAY)
    assert convo.send("tea?") == "Here are some teas."
    assert llm.calls == MAX_TOOL_ROUNDS + 1
