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
    assert line["lowest_allowed_unit_price"] == floor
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
