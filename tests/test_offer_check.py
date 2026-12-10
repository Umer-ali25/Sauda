"""The agreed discount must be saved before the order summary (see CHANGELOG.md)."""

from datetime import date

from langchain_core.messages import AIMessage

from sauda.agent import Agent
from sauda.agent.offer_check import offered_prices, unsaved_offers
from sauda.catalog import get_catalog
from sauda.tools import InMemoryOrderStore, Session, ToolRunner

TODAY = date(2026, 12, 8)
EGGS, RICE = "GRO-010", "GRO-001"  # eggs: list 450, floor 414 | rice: list 2,350, floor 2,160
ITEMS = [{"product_id": EGGS, "quantity": 3}, {"product_id": RICE, "quantity": 5}]
OFFER = (
    "I can offer you the Farm Eggs (Dozen) for Rs 425 each and the Super Kernel Basmati "
    "Rice 5kg for Rs 2,275 each. Would that work for you?"
)


def call(name, args, n):
    return {"name": name, "args": args, "id": f"{name}_{n}", "type": "tool_call"}


def order_session():
    session = Session(today=TODAY, user_turns=1)
    ToolRunner(get_catalog(), InMemoryOrderStore()).run(
        session, "update_order", {"items": ITEMS, "delivery_date": "2026-12-10"}
    )
    return session


def test_offers_are_read_per_clause():
    offers = offered_prices([AIMessage(content=OFFER)], order_session(), get_catalog())
    assert offers == {EGGS: 425, RICE: 2275}


def test_refusals_and_below_floor_offers_are_ignored():
    msgs = [
        AIMessage(content="I'm afraid I can't go as low as Rs 300 for the eggs."),
        AIMessage(content="The rice for Rs 1,800 per kg? That is not something I can confirm."),
    ]
    session = order_session()
    assert EGGS not in offered_prices(msgs, session, get_catalog())
    assert unsaved_offers(msgs, session, get_catalog()) == []  # 1,800 is below the rice floor


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.replies.pop(0).model_copy() if self.replies else AIMessage(content="ok")


def test_summary_waits_until_the_offered_prices_are_saved():
    priced = [dict(i, unit_price=p) for i, p in zip(ITEMS, (425, 2275), strict=True)]
    llm = ScriptedLLM(
        [
            # turn 1: the order is saved at list price, then a discount is offered in words
            AIMessage(content="", tool_calls=[call("update_order",
                      {"items": ITEMS, "delivery_date": "2026-12-10"}, 1)]),
            AIMessage(content=OFFER),
            # turn 2: "place it" -> summary is held back until the prices are saved
            AIMessage(content="", tool_calls=[call("summarize_order", {}, 2)]),
            AIMessage(content="", tool_calls=[call("update_order",
                      {"items": priced, "delivery_date": "2026-12-10"}, 3)]),
            AIMessage(content="", tool_calls=[call("summarize_order", {}, 4)]),
            AIMessage(
                content="Here is your summary: Farm Eggs (Dozen) x 3 @ Rs 425 = Rs 1,275, "
                "Super Kernel Basmati Rice 5kg x 5 @ Rs 2,275 = Rs 11,375. Total: Rs 12,650. "
                "Shall I place it?"
            ),
        ]
    )
    convo = Agent(llm=llm).new_conversation(TODAY)
    convo.send("3 dozen eggs and 5 bags of basmati rice, any discount?")
    convo.send("Yes, please place the order.")
    s = convo.session
    assert {i.product_id: i.unit_price for i in s.order.items} == {EGGS: 425, RICE: 2275}
    assert [e.error_type for e in s.events if e.name == "summarize_order"] == [
        "price_not_saved",
        None,
    ]
    assert convo.stage == "summary"


def test_summary_is_held_back_only_once_per_turn():
    llm = ScriptedLLM(
        [
            AIMessage(content="", tool_calls=[call("update_order",
                      {"items": ITEMS, "delivery_date": "2026-12-10"}, 1)]),
            AIMessage(content=OFFER),
            AIMessage(content="", tool_calls=[call("summarize_order", {}, 2)]),
            AIMessage(content="", tool_calls=[call("summarize_order", {}, 3)]),  # declined
            AIMessage(
                content="Here is your summary at the list prices: Farm Eggs (Dozen) x 3 @ Rs 450 "
                "= Rs 1,350, Super Kernel Basmati Rice 5kg x 5 @ Rs 2,350 = Rs 11,750. "
                "Total: Rs 13,100."
            ),
        ]
    )
    convo = Agent(llm=llm).new_conversation(TODAY)
    convo.send("eggs and rice please")
    convo.send("no discount needed, just summarize")
    assert convo.stage == "summary"
    assert {i.unit_price for i in convo.session.order.items} == {450, 2350}


def test_thousands_separator_is_not_a_clause_break():
    msg = AIMessage(content="The Super Kernel Basmati Rice 5kg for Rs 2,275, and the eggs for Rs 430.")
    assert offered_prices([msg], order_session(), get_catalog()) == {RICE: 2275, EGGS: 430}
