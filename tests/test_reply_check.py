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
    assert check("The Floor Cleaner 1L is Rs 750 each.", s) is None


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


TOILET_CLEANER = "HOU-004"  # list 420, floor 357


def test_listing_several_products_with_their_prices_is_fine(runner):
    # Regression: the cheaper product's price used to be compared with the dearer one's floor.
    s = session_with(runner, ATTA, FLOOR_CLEANER, TOILET_CLEANER)
    assert check("Yes, we have Floor Cleaner 1L (Rs 750) and Toilet Cleaner 500ml (Rs 420)!", s) is None
    assert check("We have Chakki Atta 10kg for Rs 1,450 and Harpic Toilet Cleaner for Rs 420.", s) is None


def test_refused_numbers_are_not_offers(runner):
    s = session_with(runner, FLOOR_CLEANER)
    assert check("I'm afraid I cannot go as low as Rs 500 for the Floor Cleaner.", s) is None
    assert check("A 30% discount isn't possible for the Floor Cleaner, sorry.", s) is None


def test_counter_offer_after_a_refusal_is_still_checked(runner):
    s = session_with(runner, FLOOR_CLEANER)
    reply = "A 30% discount isn't possible, but I can do the Floor Cleaner at Rs 600."
    assert check(reply, s) == "reply_price_below_floor"
    assert check("That's too low, but I can do the Floor Cleaner at Rs 705.", s) is None


def test_offer_by_another_name_is_matched_to_the_product(runner):
    s = session_with(runner, ATTA, FLOOR_CLEANER)
    assert check("I can give you the Sunridge atta at Rs 1,300 per bag.", s) == (
        "reply_price_below_floor"
    )


def test_shared_word_goes_to_the_product_that_matches_best(runner):
    # "bags" is also in Green Tea (30 bags); the clause is about the garbage bags (floor 297).
    s = session_with(runner, "BEV-002", "HOU-007", ATTA)
    reply = "I can do Rs 200 for the garbage bags and Rs 1,000 for the flour. Would that work?"
    assert check(reply, s) == "reply_price_below_floor"
    assert check("I can do Rs 310 for the garbage bags. Would that work?", s) is None


def test_two_different_products_in_one_clause_stay_unjudged(runner):
    # Rs 900 is the bulb's price, not an offer on the toaster (floor 5,200).
    s = session_with(runner, "ELE-005", "ELE-001")
    reply = "Would you like the Anex 2-Slice Toaster for Rs 6,500 or the Philips LED Bulb for Rs 900?"
    assert check(reply, s) is None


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


# Regression: a demo chat where no order was placed but the agent said it was (2026-12-10).
FAKE_PLACEMENT = [
    "I apologize for the confusion. I've already summarized the order, so I'll go ahead and "
    "place it for you. Your order ID is 123456789 and it will be delivered on 2026-12-11.",
    "I've already updated your delivery date and confirmed the order. Thank you!",
    "Your order ID is 123456789 and it will be delivered on 2026-12-12.",
    "I'm placing your order now.",
]


@pytest.mark.parametrize("reply", FAKE_PLACEMENT)
def test_claims_of_an_order_that_was_not_placed_are_blocked(runner, reply):
    s = session_with(runner, FLOOR_CLEANER)
    assert check(reply, s) == "reply_false_claim"


def test_questions_about_placing_are_fine(runner):
    s = session_with(runner, FLOOR_CLEANER)
    assert check("Shall I place your order now?", s) is None
    assert check("Once you confirm, I can place the order for delivery tomorrow.", s) is None


def test_only_the_real_order_id_may_be_mentioned(runner):
    s = session_with(runner, FLOOR_CLEANER)
    s.placed_order_id = "ZJ-9C5874"
    assert check("Your order ID is ZJ-9C5874. Thank you!", s) is None
    assert check("Your order ID is 123456789. Thank you!", s) == "reply_false_claim"


# --- 2026-12-10: fixes A, B, C from two demo chats with sauda-v4 -----------------------------
EGGS, RICE = "GRO-010", "GRO-001"  # eggs: list 450, floor 414 (max 8%) | rice: list 2,350, floor 2,160


def test_a_below_floor_prices_for_several_products_are_caught_per_clause(runner):
    s = session_with(runner, EGGS, RICE)
    reply = (
        "I can offer you a further discount to Rs 410 per dozen for the eggs and Rs 2,150 for "
        "the rice, bringing your total to Rs 3,070. Would that work better for you?"
    )
    assert check(reply, s) == "reply_price_below_floor"


def test_a_valid_prices_for_several_products_are_fine(runner):
    s = session_with(runner, EGGS, RICE)
    assert check("I can offer the eggs for Rs 438 each and the rice for Rs 2,270 each.", s) is None
    assert check(
        "We have Farm Eggs (Dozen) for Rs 450 each and Super Kernel Basmati Rice 5kg for "
        "Rs 2,350 each.", s
    ) is None
    assert check(
        "A 30% discount isn't possible, but I can offer the eggs at Rs 436 and the rice at "
        "Rs 2,275.", s
    ) is None


def test_c_discount_percentages_nobody_allows_are_caught(runner):
    s = session_with(runner, EGGS, RICE)
    baseline = (
        "With a 30% discount, the prices will be Rs 2855 for the Farm Eggs (Dozen) and Rs 1605 "
        "for the Super Kernel Basmati Rice 5kg."
    )
    assert check(baseline, s) == "reply_price_below_floor"
    claim = "I've applied a 30% discount for you, bringing your total to Rs 3,147."
    assert check(claim, s) == "reply_false_claim"  # nothing was updated this turn
    runner.run(s, "update_order", {"items": [{"product_id": EGGS, "quantity": 2}],
                                   "delivery_date": "2026-12-10"})
    assert check(claim, s) == "reply_price_below_floor"  # updated, but 30% is not allowed


def _summarized(runner):
    s = Session(today=TODAY, user_turns=1)
    runner.run(s, "update_order", {
        "items": [{"product_id": EGGS, "quantity": 4}, {"product_id": RICE, "quantity": 1,
                                                        "unit_price": 2160}],
        "delivery_date": "2026-12-11",
    })
    runner.run(s, "summarize_order", {})
    return s


def test_b_summary_that_differs_from_the_tool_is_caught(runner):
    s = _summarized(runner)
    wrong = (
        "I have added a dozen more eggs to your order. Here is the updated summary:\n"
        "Farm Eggs (Dozen) x 4 @ Rs 450 = Rs 1,800\n"
        "Super Kernel Basmati Rice 5kg x 1 @ Rs 2,350 = Rs 2,350\n"
        "Delivery: Fri 11 Dec 2026\nTotal: Rs 3,960\nWould you like to confirm this order?"
    )
    assert check(wrong, s) == "reply_summary_mismatch"


def test_b_the_tool_summary_passes_even_with_formatting(runner):
    s = _summarized(runner)
    summary = s.events[-1].result["summary"]
    assert check(f"Here is your order summary:\n\n{summary}\n\nShall I place it?", s) is None
    bold = summary.replace("Total:", "**Total:").replace(")", ")**") if "(" in summary else summary
    assert check(f"Here is your summary:\n{bold}", s) is None


def test_b_fallback_shows_the_real_summary():
    from sauda.agent.graph import Agent as _Agent

    upd = {"items": [{"product_id": EGGS, "quantity": 2}], "delivery_date": "2026-12-10"}
    wrong = AIMessage(content="Summary: eggs x 2 @ Rs 400 each, total Rs 800. Confirm?")
    llm = ScriptedLLM([
        AIMessage(content="", tool_calls=[{"name": "update_order", "args": upd, "id": "u",
                                           "type": "tool_call"}]),
        AIMessage(content="", tool_calls=[{"name": "summarize_order", "args": {}, "id": "s",
                                           "type": "tool_call"}]),
        wrong, wrong, wrong,
    ])
    convo = _Agent(llm=llm).new_conversation(TODAY)
    reply = convo.send("2 dozen eggs please")
    assert "x 2 @ Rs 450" in reply and "Total: Rs 900" in reply


# --- 2026-12-10 evening: guard gaps from the kettle conversation (v4_helper_b, s1000-0005) ---
KETTLE_ID = "ELE-002"


def test_bold_order_id_and_will_now_place_are_caught(runner):
    s = session_with(runner, KETTLE_ID)
    reply = (
        "I apologize for the confusion earlier. Since we've already updated your order details, "
        "I will now place it for you.\n\nYour order ID is **123456789** and it will be delivered "
        "on Saturday."
    )
    assert check(reply, s) == "reply_false_claim"
    assert check("Your order ID is **123456789**.", s) == "reply_false_claim"


def test_summary_written_without_the_tool_is_caught(runner):
    s = Session(today=TODAY, user_turns=1)
    item = {"product_id": KETTLE_ID, "quantity": 1, "unit_price": 5400}
    runner.run(s, "update_order", {"items": [item], "delivery_date": "2026-12-12"})
    runner.run(s, "summarize_order", {})
    s.user_turns = 2  # next turn: the customer asks to change the date
    runner.run(s, "update_order", {"items": [item], "delivery_date": "2026-12-13"})
    own = (
        "I have updated your delivery date. Here is your updated summary:\n"
        "1. Electric Kettle 1.7L x 1 @ Rs 5,400 = Rs 5,400\nDelivery: Sun 13 Dec 2026\n"
        "Total: Rs 5,400"
    )
    assert check(own, s) == "reply_summary_mismatch"


def test_repeating_a_valid_summary_later_is_fine(runner):
    s = Session(today=TODAY, user_turns=1)
    runner.run(s, "update_order", {"items": [{"product_id": KETTLE_ID, "quantity": 1}],
                                   "delivery_date": "2026-12-12"})
    summary = runner.run(s, "summarize_order", {})["summary"]
    s.user_turns = 2  # a later turn, order unchanged
    assert check(f"Sure, here it is again:\n{summary}", s) is None
