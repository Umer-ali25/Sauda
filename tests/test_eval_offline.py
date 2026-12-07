from eval_offline import args_match, summarize, training_to_openai, update_slots


def test_training_to_openai_links_tool_results_to_calls():
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "eggs"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": "a", "arguments": {"x": 1}}},
                {"type": "function", "function": {"name": "b", "arguments": {}}},
            ],
        },
        {"role": "tool", "name": "a", "content": "{}"},
        {"role": "tool", "name": "b", "content": "{}"},
    ]
    out = training_to_openai(msgs)
    ids = [c["id"] for c in out[2]["tool_calls"]]
    assert [m["tool_call_id"] for m in out[3:]] == ids
    assert out[2]["tool_calls"][0]["function"]["arguments"] == '{"x": 1}'


def test_args_match_rules():
    gold = {"items": [{"product_id": "GRO-010", "quantity": 2, "unit_price": 430}]}
    assert args_match("update_order", gold, {"items": [{"product_id": "gro-010", "quantity": "2",
                                                         "unit_price": 430.0}]})  # fmt: skip
    assert not args_match("update_order", gold, {"items": [{"product_id": "GRO-010",
                                                             "quantity": 3}]})  # fmt: skip
    assert args_match("search_catalog", {"query": "eggs"}, {"query": "dozen eggs"})
    assert not args_match("check_stock", {"product_id": "A", "quantity": 2},
                          {"product_id": "A", "quantity": 1})  # fmt: skip


def test_update_slots_counts_partial_credit():
    gold = {"items": [{"product_id": "A", "quantity": 2, "unit_price": 100}],
            "delivery_date": "2026-12-03"}  # fmt: skip
    pred = {"items": [{"product_id": "A", "quantity": 2, "unit_price": 90}],
            "delivery_date": "2026-12-03"}  # fmt: skip
    assert update_slots(gold, pred) == (4, 3)


def test_summarize_rates():
    steps = [
        {"gold": "text", "pred": "text", "parse_ok": True, "action_correct": True},
        {"gold": "tool:place_order", "pred": "text", "parse_ok": True, "action_correct": False},
        {"gold": "text", "pred": "tool:place_order", "parse_ok": True, "action_correct": False},
    ]
    s = summarize(steps)
    assert s["action_accuracy"] == round(1 / 3, 4)
    assert s["premature_place_order"] == 1 and s["tool_selection_accuracy"] == 0
