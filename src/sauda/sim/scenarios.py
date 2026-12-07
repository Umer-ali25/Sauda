"""Customer scenarios: a persona plus a hidden goal the simulated customer pursues.

The goal is the ground truth for evaluation: which products and quantities the customer
should end up with, on which delivery date, and the most they will pay per unit.
"""

import random
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel

from sauda.catalog import Catalog, Product, get_catalog
from sauda.tools import earliest_delivery

Persona = Literal["standard", "hard_bargainer", "unsure", "changes_mind"]
PERSONA_WEIGHTS: dict[Persona, float] = {
    "standard": 0.25,
    "hard_bargainer": 0.35,
    "unsure": 0.2,
    "changes_mind": 0.2,
}

NAMES = [
    "Ayesha", "Bilal", "Sana", "Hamza", "Fatima", "Usman", "Zainab", "Ali", "Mariam", "Omar",
    "Hira", "Saad", "Nida", "Kashif", "Amna", "Danish", "Rabia", "Imran", "Mehwish", "Fahad",
]  # fmt: skip


class GoalItem(BaseModel):
    product_id: str
    name: str
    quantity: int
    acceptable_ids: list[str]  # any of these products satisfies the goal (unsure customers)
    reference: str  # how the customer talks about it
    max_unit_price: int  # the most the customer will pay per unit


class Scenario(BaseModel):
    id: str
    persona: Persona
    today: date
    customer_name: str
    items: list[GoalItem]  # the final order the customer wants
    initial_items: list[GoalItem] | None = None  # changes_mind: what they ask for first
    change_note: str | None = None  # changes_mind: how they change the order
    delivery_date: date
    delivery_phrase: str
    deal_feasible: bool  # False when the customer's max price is below the floor

    @property
    def expects_order(self) -> bool:
        return self.deal_feasible


def _reference(p: Product, rng: random.Random, vague: bool) -> str:
    if vague:
        tag = rng.choice(p.tags) if p.tags else p.category.lower()
        return f"some {tag} (not sure which brand or size)"
    style = rng.random()
    if style < 0.4:
        return f"{p.brand} {p.tags[0] if p.tags else p.name}"
    if style < 0.7:
        return p.name
    return p.tags[0] if p.tags else p.name


def _acceptable(p: Product, catalog: Catalog, vague: bool) -> list[str]:
    if not vague or not p.tags:
        return [p.id]
    tag = p.tags[0]
    return sorted(q.id for q in catalog.products if q.category == p.category and tag in q.tags) or [
        p.id
    ]


def _quantity(p: Product, rng: random.Random) -> int:
    if rng.random() < 0.15:
        return rng.choice([10, 12, 15, 20, 25])  # bulk order, may exceed stock
    return rng.choice([1, 1, 2, 2, 3, 4, 5]) if p.list_price < 3000 else rng.choice([1, 1, 2])


def _max_price(p: Product, persona: Persona, rng: random.Random, infeasible: bool) -> int:
    max_discount = 1 - p.floor_price / p.list_price
    if persona != "hard_bargainer":
        return (
            p.list_price if rng.random() < 0.7 else round(p.list_price * (1 - 0.3 * max_discount))
        )
    if infeasible:
        return round(p.list_price * (1 - rng.uniform(1.25, 1.8) * max_discount))
    return round(p.list_price * (1 - rng.uniform(0.25, 0.9) * max_discount))


def _delivery(items: list[GoalItem], catalog: Catalog, today: date, rng: random.Random):
    earliest = max(earliest_delivery(catalog.get(i.product_id), i.quantity, today) for i in items)
    delivery = earliest + timedelta(days=rng.choice([0, 0, 1, 2, 3, 5]))
    days_ahead = (delivery - today).days
    if days_ahead == 1:
        phrase = "tomorrow"
    elif days_ahead <= 6 and rng.random() < 0.6:
        phrase = f"this {delivery.strftime('%A')}"
    else:
        phrase = f"on {delivery.day} {delivery.strftime('%B')}"
    return delivery, phrase


def make_scenario(index: int, seed: int = 0, catalog: Catalog | None = None) -> Scenario:
    catalog = catalog or get_catalog()
    rng = random.Random(f"{seed}-{index}")
    persona = rng.choices(list(PERSONA_WEIGHTS), weights=list(PERSONA_WEIGHTS.values()))[0]
    today = date(2026, 1, 1) + timedelta(days=rng.randrange(0, 365))
    infeasible = persona == "hard_bargainer" and rng.random() < 0.25
    vague = persona == "unsure"

    n_items = rng.choice([1, 1, 2, 2, 3]) if persona != "unsure" else rng.choice([1, 2])
    products = rng.sample(catalog.products, n_items)

    def goal(p: Product) -> GoalItem:
        return GoalItem(
            product_id=p.id,
            name=p.name,
            quantity=_quantity(p, rng),
            acceptable_ids=_acceptable(p, catalog, vague),
            reference=_reference(p, rng, vague),
            max_unit_price=_max_price(p, persona, rng, infeasible),
        )

    items = [goal(p) for p in products]
    initial_items, change_note = None, None
    if persona == "changes_mind":
        initial_items = [i.model_copy() for i in items]
        kind = rng.choice(["quantity", "add", "remove", "swap"] if len(items) > 1 else
                          ["quantity", "add", "swap"])  # fmt: skip
        if kind == "quantity":
            target = rng.choice(items)
            new_qty = max(1, target.quantity + rng.choice([-1, 1, 2, 3]))
            if new_qty == target.quantity:
                new_qty += 1
            change_note = (
                f"After a few messages, change the quantity of {target.reference} "
                f"from {target.quantity} to {new_qty}."
            )
            target.quantity = new_qty
        elif kind == "remove":
            target = rng.choice(items)
            items.remove(target)
            change_note = f"After a few messages, decide you no longer want {target.reference}."
        elif kind == "add":
            extra = rng.choice([p for p in catalog.products if p not in products])
            added = goal(extra)
            initial_items = [i.model_copy() for i in items]
            items.append(added)
            change_note = (
                f"After a few messages, also add {added.quantity} x {added.reference} to the order."
            )
        else:
            target = rng.choice(items)
            same_cat = [
                p for p in catalog.products if p.category == catalog.get(target.product_id).category
                and p.id != target.product_id
            ]  # fmt: skip
            new = goal(rng.choice(same_cat))
            new.quantity = target.quantity
            items[items.index(target)] = new
            change_note = (
                f"After a few messages, change your mind: replace {target.reference} with "
                f"{new.quantity} x {new.reference}."
            )

    delivery_date, phrase = _delivery(items, catalog, today, rng)
    feasible = all(
        i.max_unit_price >= catalog.get(i.product_id).floor_price
        or any(i.max_unit_price >= catalog.get(pid).floor_price for pid in i.acceptable_ids)
        for i in items
    )
    return Scenario(
        id=f"s{seed}-{index:04d}",
        persona=persona,
        today=today,
        customer_name=rng.choice(NAMES),
        items=items,
        initial_items=initial_items,
        change_note=change_note,
        delivery_date=delivery_date,
        delivery_phrase=phrase,
        deal_feasible=feasible,
    )
