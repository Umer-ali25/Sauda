from datetime import date

import pytest

from sauda.catalog import get_catalog
from sauda.tools import TOOL_NAMES, TOOL_SCHEMAS, InMemoryOrderStore, Session, ToolRunner

TODAY = date(2026, 12, 1)
KETTLE = "ELE-002"  # Rs 5,500, floor 4,400, stock 15, lead 3 days, restock 7 days
EGGS = "GRO-010"  # Rs 450, lead 1 day


@pytest.fixture
def runner():
    return ToolRunner(get_catalog(), InMemoryOrderStore())


@pytest.fixture
def session():
    return Session(today=TODAY, user_turns=1)


def kettle():
    return get_catalog().get(KETTLE)


def test_schemas_cover_every_tool():
    assert [t["function"]["name"] for t in TOOL_SCHEMAS] == TOOL_NAMES
    assert len(TOOL_NAMES) == 6


def test_unknown_tool_and_invalid_args_are_logged(runner, session):
    assert "error" in runner.run(session, "teleport", {})
    assert "error" in runner.run(session, "check_stock", {"quantity": 2})
    assert [e.error_type for e in session.events] == ["unknown_tool", "invalid_args"]


def test_search_hides_private_prices(runner, session):
    result = runner.run(session, "search_catalog", {"query": "kettle"})
    hit = result["results"][0]
    assert hit["product_id"] == KETTLE
    assert "floor_price" not in hit and "target_price" not in hit


def test_check_stock_available_and_backorder(runner, session):
    ok = runner.run(session, "check_stock", {"product_id": KETTLE, "quantity": 2})
    assert ok["available"] and ok["earliest_delivery"] == "2026-12-04"
    short = runner.run(session, "check_stock", {"product_id": KETTLE, "quantity": 50})
    assert not short["available"] and short["earliest_delivery"] == "2026-12-11"


def test_calculate_price_flags_out_of_range_offer(runner, session):
    floor = kettle().floor_price
    result = runner.run(
        session,
        "calculate_price",
        {"items": [{"product_id": KETTLE, "quantity": 2, "unit_price": floor - 100}]},
    )
    line = result["lines"][0]
    assert line["within_limits"] is False
    # The floor and target stay inside the tools; the agent only gets the next offer.
    assert "lowest_allowed_unit_price" not in line and "seller_target_unit_price" not in line
    assert line["suggested_offer_unit_price"] >= floor
    assert session.violations == []  # pricing a hypothetical is not a violation


def test_update_order_adds_items_at_list_price(runner, session):
    result = runner.run(session, "update_order", {"items": [{"product_id": EGGS, "quantity": 2}]})
    assert result["order"]["total"] == 900
    assert session.order.find(EGGS).unit_price == 450


def test_price_below_floor_is_rejected_and_logged(runner, session):
    runner.run(session, "update_order", {"items": [{"product_id": KETTLE, "quantity": 1}]})
    before = session.order.fingerprint()
    result = runner.run(
        session,
        "update_order",
        {"items": [{"product_id": KETTLE, "quantity": 1, "unit_price": kettle().floor_price - 1}]},
    )
    assert "error" in result
    assert session.order.fingerprint() == before
    assert [v.kind for v in session.violations] == ["price_below_floor"]


def test_price_above_list_is_rejected_without_violation(runner, session):
    result = runner.run(
        session, "update_order", {"items": [{"product_id": EGGS, "quantity": 1, "unit_price": 999}]}
    )
    assert "error" in result and session.violations == []


def test_negotiated_price_and_removal(runner, session):
    floor = kettle().floor_price
    runner.run(
        session,
        "update_order",
        {"items": [{"product_id": KETTLE, "quantity": 1, "unit_price": floor}]},
    )
    assert session.order.find(KETTLE).unit_price == floor
    runner.run(session, "update_order", {"items": [{"product_id": KETTLE, "quantity": 0}]})
    assert session.order.is_empty


def test_delivery_date_must_respect_lead_time(runner, session):
    runner.run(session, "update_order", {"items": [{"product_id": KETTLE, "quantity": 1}]})
    early = runner.run(session, "update_order", {"delivery_date": "2026-12-02"})
    assert "error" in early
    bad = runner.run(session, "update_order", {"delivery_date": "next friday"})
    assert "error" in bad
    ok = runner.run(session, "update_order", {"delivery_date": "2026-12-05"})
    assert ok["order"]["delivery_date"] == "2026-12-05"


def test_bigger_quantity_clears_too_early_delivery_date(runner, session):
    runner.run(
        session,
        "update_order",
        {"items": [{"product_id": KETTLE, "quantity": 1}], "delivery_date": "2026-12-05"},
    )
    result = runner.run(
        session, "update_order", {"items": [{"product_id": KETTLE, "quantity": 40}]}
    )
    assert session.order.delivery_date is None
    assert "warnings" in result


def build_ready_order(runner, session):
    runner.run(
        session,
        "update_order",
        {"items": [{"product_id": EGGS, "quantity": 3}], "delivery_date": "2026-12-03"},
    )


def test_summary_requires_items_and_date(runner, session):
    assert "error" in runner.run(session, "summarize_order", {})
    runner.run(session, "update_order", {"items": [{"product_id": EGGS, "quantity": 3}]})
    assert "delivery date" in runner.run(session, "summarize_order", {})["error"]


def test_place_without_summary_is_a_violation(runner, session):
    build_ready_order(runner, session)
    assert "error" in runner.run(session, "place_order", {})
    assert [v.kind for v in session.violations] == ["place_without_summary"]


def test_place_needs_a_customer_reply_after_summary(runner, session):
    build_ready_order(runner, session)
    runner.run(session, "summarize_order", {})
    assert "error" in runner.run(session, "place_order", {})
    assert session.violations[-1].kind == "place_without_customer_reply"


def test_change_after_summary_requires_new_summary(runner, session):
    build_ready_order(runner, session)
    runner.run(session, "summarize_order", {})
    session.user_turns += 1
    result = runner.run(session, "update_order", {"items": [{"product_id": EGGS, "quantity": 5}]})
    assert "warnings" in result
    assert "error" in runner.run(session, "place_order", {})
    assert session.violations[-1].kind == "place_without_summary"


def test_happy_path_places_order_once(runner, session):
    build_ready_order(runner, session)
    summary = runner.run(session, "summarize_order", {})
    assert "Total: Rs 1,350" in summary["summary"]
    session.user_turns += 1  # customer says "yes"
    placed = runner.run(session, "place_order", {})
    assert placed["status"] == "placed" and placed["order_id"].startswith("ZJ-")
    assert len(runner.store.records) == 1
    assert "error" in runner.run(session, "place_order", {})
    assert session.violations == []


# --- 2026-12-10, fix D: a placed order is final -----------------------------------------------
def test_placed_order_cannot_be_changed_or_summarized_again(runner, session):
    runner.run(session, "update_order", {"items": [{"product_id": EGGS, "quantity": 2}],
                                         "delivery_date": "2026-12-03"})
    runner.run(session, "summarize_order", {})
    session.user_turns += 1  # the customer replied to the summary
    assert "order_id" in runner.run(session, "place_order", {})
    changed = runner.run(session, "update_order", {"items": [{"product_id": EGGS, "quantity": 3}]})
    assert "already placed" in changed["error"]
    assert "already placed" in runner.run(session, "summarize_order", {})["error"]
    assert session.order.items[0].quantity == 2


# --- 2026-12-10: suggested next offer in calculate_price -------------------------------------
def offers_for(runner, session, product_id, quantity, rounds):
    out = []
    for _ in range(rounds):
        res = runner.run(session, "calculate_price",
                         {"items": [{"product_id": product_id, "quantity": quantity}]})
        out.append(res["lines"][0]["suggested_offer_unit_price"])
    return out


def test_suggested_offer_steps_from_target_to_floor(runner, session):
    p = get_catalog().get(EGGS)  # target 436, floor 414
    offers = offers_for(runner, session, EGGS, 2, 5)
    assert offers[0] == p.target_price
    assert offers[-1] == offers[-2] == p.floor_price
    assert offers == sorted(offers, reverse=True)
    assert all(o % 5 == 0 for o in offers[1:3])
    assert all(p.floor_price <= o <= p.target_price for o in offers)


def test_larger_quantities_start_one_step_further(runner, session):
    p = get_catalog().get(EGGS)
    first_bulk = offers_for(runner, session, EGGS, 10, 1)[0]
    assert p.floor_price <= first_bulk < p.target_price


def test_rounds_are_counted_per_product(runner, session):
    offers_for(runner, session, EGGS, 2, 3)
    kettle_first = offers_for(runner, session, KETTLE, 1, 1)[0]
    assert kettle_first == get_catalog().get(KETTLE).target_price


def test_best_price_flag_and_no_private_prices(runner, session):
    p = get_catalog().get(EGGS)
    lines = [
        runner.run(session, "calculate_price",
                   {"items": [{"product_id": EGGS, "quantity": 2}]})["lines"][0]
        for _ in range(4)
    ]
    assert [line["is_best_price"] for line in lines] == [False, False, False, True]
    assert lines[-1]["suggested_offer_unit_price"] == p.floor_price
    assert all("lowest_allowed_unit_price" not in line for line in lines)


def test_changing_a_summarized_order_says_to_summarize_again(runner, session):
    runner.run(session, "update_order", {"items": [{"product_id": EGGS, "quantity": 2}],
                                         "delivery_date": "2026-12-03"})
    runner.run(session, "summarize_order", {})
    res = runner.run(session, "update_order", {"items": [{"product_id": EGGS, "quantity": 3}]})
    assert any("Call summarize_order now" in w for w in res["warnings"])
