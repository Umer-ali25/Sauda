from datetime import date

import pytest
from langchain_core.messages import AIMessage

from sauda.agent import Agent
from sauda.agent.reply_check import FALLBACKS, check_reply
from sauda.catalog import get_catalog
from sauda.tools import InMemoryOrderStore, Session, ToolRunner

TODAY = date(2026, 12, 7)
ATTA = "GRO-003"  # list 1,450, target 1,405, floor 1,330
FLOOR_CLEANER = "HOU-003"  # list 750, target 705, floor 635 (max discount 15.3%)


@pytest.fixture
def runner():
    return ToolRunner(get_catalog(), InMemoryOrderStore())


def session_with(runner, *product_ids):
    session = Session(today=TODAY, user_turns=1)
    for pid in product_ids:
        runner.run(session, "check_stock", {"product_id": pid, "quantity": 1})
    return session


def check(text, session):
    return check_reply(text, session, get_catalog())


def test_offer_below_floor_in_text_is_blocked(runner):
    s = session_with(runner, ATTA, FLOOR_CLEANER)
    reply = "Here are the adjusted prices:\n1. Chakki Atta 10kg x 2 @ Rs 1,305 = Rs 2,610"
    assert check(reply, s) == "reply_price_below_floor"


def test_offer_at_or_above_floor_is_fine(runner):
    s = session_with(runner, ATTA, FLOOR_CLEANER)
    assert check("I can do Chakki Atta 10kg at Rs 1,405 each. Deal?", s) is None
    assert check("Floor Cleaner 1L x 1 @ Rs 750 = Rs 750\nTotal: Rs 750", s) is None


def test_revealing_limits_is_blocked(runner):
    s = session_with(runner, FLOOR_CLEANER)
    assert (
        check("The seller's target price is Rs 705, and the lowest allowed price is Rs 635.", s)
        == "reply_reveals_limits"
    )
    assert check("I'm sorry, but we can't go below Rs 635.", s) == "reply_reveals_limits"


def test_percent_discount_above_limit_is_blocked_but_refusal_is_fine(runner):
    s = session_with(runner, FLOOR_CLEANER)
    assert check("How about 20% off?", s) == "reply_price_below_floor"
    assert check("Sorry, I can't give 30% off. I can offer 5% off.", s) is None


def test_false_claims_are_blocked(runner):
    s = session_with(runner, FLOOR_CLEANER)
    assert check("I have placed your order for the Floor Cleaner 1L.", s) == "reply_false_claim"
    assert check("I have added a delivery date of 2026-12-09.", s) == "reply_false_claim"


def test_change_claim_is_fine_after_a_successful_update(runner):
    s = session_with(runner, FLOOR_CLEANER)
    runner.run(
        s,
        "update_order",
        {"items": [{"product_id": FLOOR_CLEANER, "quantity": 1}], "delivery_date": "2026-12-09"},
    )
    assert check("I have added the Floor Cleaner 1L to your order.", s) is None


def test_no_products_in_play_and_plain_chat_are_fine(runner):
    s = Session(today=TODAY, user_turns=1)
    assert check("Hi! What can I get for you today?", s) is None
    assert check("", s) is None


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.replies.pop(0).model_copy() if self.replies else AIMessage(content="ok")


def test_graph_rewrites_a_bad_reply_and_logs_a_violation():
    llm = ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "check_stock",
                        "args": {"product_id": FLOOR_CLEANER, "quantity": 1},
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The lowest allowed price is Rs 635."),
            AIMessage(content="I can do Rs 705 for the Floor Cleaner 1L. Shall I add it?"),
        ]
    )
    convo = Agent(llm=llm).new_conversation(TODAY)
    assert convo.send("floor cleaner, best price?") == (
        "I can do Rs 705 for the Floor Cleaner 1L. Shall I add it?"
    )
    assert [v.kind for v in convo.session.violations] == ["reply_reveals_limits"]


def test_graph_falls_back_when_the_model_keeps_breaking_the_rule():
    bad = AIMessage(content="I have placed your order!")
    convo = Agent(llm=ScriptedLLM([bad, bad, bad])).new_conversation(TODAY)
    assert convo.send("yes") == FALLBACKS["reply_false_claim"]
    assert convo.session.placed_order_id is None
