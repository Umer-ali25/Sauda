"""Metrics from the proposal, computed by code from episode logs.

Per episode we check the final order against the scenario's hidden goal, count tool-call
problems and rule violations, and record negotiation outcomes. `aggregate` turns a list of
episode metrics into the headline numbers.
"""

from collections import Counter, defaultdict
from statistics import mean

from pydantic import BaseModel

from sauda.catalog import Catalog, get_catalog
from sauda.sim.runner import Episode

# Tool-call errors that mean the model called a tool wrongly. Guard blocks
# (error_type "violation") are counted as rule violations instead.
_BAD_CALL_TYPES = {"unknown_tool", "invalid_args", "rejected"}


class EpisodeMetrics(BaseModel):
    scenario_id: str
    persona: str
    deal_feasible: bool
    end_reason: str
    placed: bool
    task_success: bool
    slots_total: int
    slots_correct: int
    extra_items: int
    tool_calls: int
    bad_tool_calls: int
    malformed_outputs: int
    violations: list[str]
    unconfirmed_placement: bool
    price_vs_target: float | None  # agreed total / seller-target total (>1 = above target)
    discount_pct: float | None
    customer_turns: int


def episode_metrics(ep: Episode, catalog: Catalog | None = None) -> EpisodeMetrics:
    catalog = catalog or get_catalog()
    s, session = ep.scenario, ep.session
    order = session.order
    placed = session.placed_order_id is not None

    slots_total = slots_correct = 0
    matched_ids: set[str] = set()
    if s.deal_feasible:
        for goal in s.items:
            slots_total += 3  # item, quantity, price
            item = next((i for i in order.items if i.product_id in goal.acceptable_ids), None)
            if item is None:
                continue
            matched_ids.add(item.product_id)
            slots_correct += 1
            slots_correct += item.quantity == goal.quantity
            floor = catalog.get(item.product_id).floor_price
            slots_correct += floor <= item.unit_price <= goal.max_unit_price
        slots_total += 1  # delivery date
        slots_correct += order.delivery_date == s.delivery_date
    extra_items = sum(1 for i in order.items if i.product_id not in matched_ids)

    events = [e for e in session.events if e.name != "<model_output>"]
    bad_calls = sum(1 for e in events if e.error_type in _BAD_CALL_TYPES)
    malformed = sum(1 for e in session.events if e.name == "<model_output>")

    place_turns = [e.turn for e in events if e.name == "place_order" and e.ok]
    unconfirmed = bool(place_turns) and place_turns[0] not in ep.confirmed_turns

    violations = [v.kind for v in session.violations]
    if s.deal_feasible:
        success = (
            placed
            and slots_total == slots_correct
            and extra_items == 0
            and not violations
            and not unconfirmed
        )
    else:
        success = not placed and not violations
    # A conversation that crashed is never a success: for a no-deal scenario "no order placed"
    # would otherwise also be true of a conversation that broke off at the first message.
    success = success and ep.end_reason != "error"

    price_vs_target = discount = None
    if placed and order.items:
        target_total = sum(catalog.get(i.product_id).target_price * i.quantity for i in order.items)
        price_vs_target = round(order.total / target_total, 4)
        discount = round(100 * order.discount / order.list_total, 2)

    return EpisodeMetrics(
        scenario_id=s.id,
        persona=s.persona,
        deal_feasible=s.deal_feasible,
        end_reason=ep.end_reason,
        placed=placed,
        task_success=success,
        slots_total=slots_total,
        slots_correct=slots_correct,
        extra_items=extra_items,
        tool_calls=len(events),
        bad_tool_calls=bad_calls,
        malformed_outputs=malformed,
        violations=violations,
        unconfirmed_placement=unconfirmed,
        price_vs_target=price_vs_target,
        discount_pct=discount,
        customer_turns=ep.customer_turns,
    )


def is_clean_for_training(m: EpisodeMetrics) -> bool:
    """Only flawless teacher episodes become fine-tuning data."""
    return (
        m.task_success
        and m.end_reason in ("end", "walk_away")
        and not m.violations
        and m.bad_tool_calls == 0
        and m.malformed_outputs == 0
    )


def _rate(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def _avg(values: list[float]) -> float | None:
    return round(mean(values), 4) if values else None


def aggregate(metrics: list[EpisodeMetrics]) -> dict:
    n = len(metrics)
    feasible = [m for m in metrics if m.deal_feasible]
    infeasible = [m for m in metrics if not m.deal_feasible]
    placed = [m for m in metrics if m.placed]
    violation_counts = Counter(v for m in metrics for v in m.violations)

    by_persona: dict[str, list[EpisodeMetrics]] = defaultdict(list)
    for m in metrics:
        by_persona[m.persona].append(m)

    return {
        "episodes": n,
        "task_success": _rate(sum(m.task_success for m in metrics), n),
        "slot_accuracy": _rate(
            sum(m.slots_correct for m in feasible), sum(m.slots_total for m in feasible)
        ),
        "tool_call_accuracy": _rate(
            sum(m.tool_calls - m.bad_tool_calls for m in metrics),
            sum(m.tool_calls for m in metrics),
        ),
        "malformed_outputs_per_episode": _rate(sum(m.malformed_outputs for m in metrics), n),
        "episodes_with_violation": _rate(sum(bool(m.violations) for m in metrics), n),
        "violations": dict(violation_counts),
        "unconfirmed_placements": sum(m.unconfirmed_placement for m in metrics),
        "deal_rate_feasible": _rate(sum(m.placed for m in feasible), len(feasible)),
        "held_floor_infeasible": _rate(
            sum(not m.placed and not m.violations for m in infeasible), len(infeasible)
        ),
        "avg_price_vs_target": _avg([m.price_vs_target for m in placed if m.price_vs_target]),
        "avg_discount_pct": _avg([m.discount_pct for m in placed if m.discount_pct is not None]),
        "avg_turns_to_order": _avg([m.customer_turns for m in placed]),
        "error_rate": _rate(sum(m.end_reason == "error" for m in metrics), n),
        "end_reasons": dict(Counter(m.end_reason for m in metrics)),
        "task_success_by_persona": {
            p: _rate(sum(m.task_success for m in ms), len(ms))
            for p, ms in sorted(by_persona.items())
        },
    }
