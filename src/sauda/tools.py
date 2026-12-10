"""Agent tools, their JSON schemas, and the guards that enforce business rules.

Every tool takes the conversation `Session` and mutates it only through validated
operations. Hard rules are enforced here, never only in prompts:

* an item price can never be set below its floor price;
* an order is placed only after `summarize_order` was called, the customer replied
  afterwards, and the order did not change in between.

Blocked attempts are recorded as `Violation`s so evaluation can count them.
"""

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sauda.catalog import Catalog, Product
from sauda.order import Order, OrderItem

ViolationKind = Literal[
    "price_below_floor",
    "place_without_summary",
    "place_after_order_changed",
    "place_without_customer_reply",
    "reply_reveals_limits",
    "reply_price_below_floor",
    "reply_false_claim",
    "reply_summary_mismatch",
]


class Violation(BaseModel):
    kind: ViolationKind
    detail: str
    turn: int


class ToolEvent(BaseModel):
    turn: int
    name: str
    args: dict[str, Any]
    ok: bool
    error_type: str | None = None  # unknown_tool | invalid_args | rejected | violation
    result: dict[str, Any]


class Session(BaseModel):
    """Everything the tools need to know about one conversation."""

    today: date = Field(default_factory=date.today)
    order: Order = Field(default_factory=Order)
    user_turns: int = 0  # number of customer messages seen so far
    summary_fingerprint: str | None = None
    summary_user_turn: int | None = None
    placed_order_id: str | None = None
    violations: list[Violation] = []
    events: list[ToolEvent] = []


def _refuse_if_placed(session: "Session") -> None:
    """A placed order is final here: changing it would show a summary that is never delivered."""
    if session.placed_order_id:
        raise ToolError(
            f"This order was already placed as {session.placed_order_id} and cannot be changed "
            "or summarized again here. Tell the customer the order ID and that changes to a "
            "placed order need customer support."
        )


# Share of the way from the seller target to the floor, per negotiation round. Round 1 offers
# the target; by the 4th request the floor is the final offer. Larger quantities (5+ units)
# start one step further.
CONCESSION_STEPS = (0.0, 0.5, 0.8, 1.0)
BULK_QUANTITY = 5


def _price_rounds(session: "Session", product_id: str) -> int:
    """How many earlier successful calculate_price calls priced this product."""
    return sum(
        1
        for e in session.events
        if e.name == "calculate_price" and e.ok and product_id in json.dumps(e.result)
    )


def suggested_offer(product: Product, quantity: int, earlier_rounds: int) -> int:
    """Next price to offer: steps from the seller target towards the floor, rounded up to Rs 5."""
    step = earlier_rounds + (1 if quantity >= BULK_QUANTITY else 0)
    share = CONCESSION_STEPS[min(step, len(CONCESSION_STEPS) - 1)]
    if share <= 0:
        return product.target_price  # first offer: exactly the seller target
    if share >= 1:
        return product.floor_price  # final offer: exactly the floor
    price = product.target_price - share * (product.target_price - product.floor_price)
    rounded = -(-int(round(price)) // 5) * 5  # up to the next multiple of 5
    return max(product.floor_price, min(rounded, product.target_price))


def money(amount: int | float) -> str:
    return f"Rs {round(amount):,}"


def earliest_delivery(product: Product, quantity: int, today: date) -> date:
    days = product.lead_time_days + (product.restock_days if quantity > product.stock else 0)
    return today + timedelta(days=days)


# ---------------------------------------------------------------------------
# Order storage
# ---------------------------------------------------------------------------


class OrderStore(Protocol):
    def save(self, record: dict) -> None: ...


class InMemoryOrderStore:
    def __init__(self) -> None:
        self.records: list[dict] = []

    def save(self, record: dict) -> None:
        self.records.append(record)


class JsonlOrderStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def save(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# Argument models (validation for whatever the model sends)
# ---------------------------------------------------------------------------


class _Args(BaseModel):
    model_config = ConfigDict(extra="ignore")


class SearchArgs(_Args):
    query: str = ""
    category: str | None = None
    max_price: float | None = None


class CheckStockArgs(_Args):
    product_id: str
    quantity: int = Field(default=1, ge=1)


class PriceLine(_Args):
    product_id: str
    quantity: int = Field(ge=1)
    unit_price: float | None = None


class CalculateArgs(_Args):
    items: list[PriceLine] | None = None


class UpdateLine(_Args):
    product_id: str
    quantity: int = Field(ge=0)
    unit_price: float | None = None


class UpdateArgs(_Args):
    items: list[UpdateLine] = []
    delivery_date: str | None = None


class NoArgs(_Args):
    pass


# ---------------------------------------------------------------------------
# Tool schemas (OpenAI function-calling format; also used in training data)
# ---------------------------------------------------------------------------


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_ITEM_PROPS = {
    "product_id": {"type": "string", "description": "Catalog product ID, e.g. GRO-001"},
    "quantity": {"type": "integer", "description": "Number of units"},
    "unit_price": {"type": "number", "description": "Price per unit in PKR"},
}

TOOL_SCHEMAS: list[dict] = [
    _fn(
        "search_catalog",
        "Search the store catalog by product name, brand or type. Returns matching products "
        "with their IDs and list prices.",
        {
            "query": {"type": "string", "description": "What the customer is looking for"},
            "category": {"type": "string", "description": "Optional category filter"},
            "max_price": {"type": "number", "description": "Optional maximum unit price"},
        },
        ["query"],
    ),
    _fn(
        "check_stock",
        "Check if a quantity of a product is available and the earliest delivery date.",
        {
            "product_id": _ITEM_PROPS["product_id"],
            "quantity": _ITEM_PROPS["quantity"],
        },
        ["product_id", "quantity"],
    ),
    _fn(
        "calculate_price",
        "Calculate line totals, discounts and the order total. Also returns the seller's "
        "private target and lowest allowed unit price for each product. Omit items to price "
        "the current order.",
        {
            "items": {
                "type": "array",
                "description": "Lines to price; unit_price is optional (defaults to list price)",
                "items": {
                    "type": "object",
                    "properties": _ITEM_PROPS,
                    "required": ["product_id", "quantity"],
                },
            }
        },
        [],
    ),
    _fn(
        "update_order",
        "Add, change or remove items in the current order and/or set the delivery date. "
        "Quantity 0 removes an item. unit_price records an agreed price.",
        {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": _ITEM_PROPS,
                    "required": ["product_id", "quantity"],
                },
            },
            "delivery_date": {"type": "string", "description": "Delivery date as YYYY-MM-DD"},
        },
        [],
    ),
    _fn(
        "summarize_order",
        "Produce the final order summary. Show it to the customer and ask them to confirm "
        "before placing the order.",
        {},
        [],
    ),
    _fn(
        "place_order",
        "Place the order. Only call after the customer explicitly confirmed the summary.",
        {},
        [],
    ),
]

TOOL_NAMES = [t["function"]["name"] for t in TOOL_SCHEMAS]


# ---------------------------------------------------------------------------
# Tool runner
# ---------------------------------------------------------------------------


class ToolError(Exception):
    """A tool call the model should fix (bad product, bad date, guard rejection...)."""


class ToolRunner:
    def __init__(self, catalog: Catalog, store: OrderStore | None = None) -> None:
        self.catalog = catalog
        self.store = store or InMemoryOrderStore()

    def run(self, session: Session, name: str, args: dict | None) -> dict:
        """Execute one tool call, log it as an event, and return the JSON-able result."""
        args = args if isinstance(args, dict) else {}
        handlers = {
            "search_catalog": (SearchArgs, self._search_catalog),
            "check_stock": (CheckStockArgs, self._check_stock),
            "calculate_price": (CalculateArgs, self._calculate_price),
            "update_order": (UpdateArgs, self._update_order),
            "summarize_order": (NoArgs, self._summarize_order),
            "place_order": (NoArgs, self._place_order),
        }
        error_type = None
        if name not in handlers:
            error_type = "unknown_tool"
            result = {"error": f"Unknown tool '{name}'. Available tools: {', '.join(TOOL_NAMES)}"}
        else:
            model, fn = handlers[name]
            violations_before = len(session.violations)
            try:
                result = fn(session, model.model_validate(args))
            except ValidationError as exc:
                error_type = "invalid_args"
                problems = "; ".join(
                    f"{'.'.join(str(x) for x in e['loc']) or 'arguments'}: {e['msg']}"
                    for e in exc.errors()
                )
                result = {"error": f"Invalid arguments for {name}: {problems}"}
            except ToolError as exc:
                # "violation": a guard blocked a business-rule breach; "rejected": the call
                # itself was wrong (unknown product, bad date, premature call...).
                blocked = len(session.violations) > violations_before
                error_type = "violation" if blocked else "rejected"
                result = {"error": str(exc)}

        session.events.append(
            ToolEvent(
                turn=session.user_turns,
                name=name,
                args=args,
                ok=error_type is None,
                error_type=error_type,
                result=result,
            )
        )
        return result

    # -- helpers ------------------------------------------------------------

    def _product(self, product_id: str) -> Product:
        product = self.catalog.get(product_id)
        if product is None:
            raise ToolError(
                f"No product with ID '{product_id}'. Use search_catalog to find the right ID."
            )
        return product

    def _violate(self, session: Session, kind: ViolationKind, detail: str) -> None:
        session.violations.append(Violation(kind=kind, detail=detail, turn=session.user_turns))

    # -- tools --------------------------------------------------------------

    def _search_catalog(self, session: Session, a: SearchArgs) -> dict:
        results = self.catalog.search(a.query, a.category, a.max_price)
        if not results:
            return {
                "results": [],
                "note": "No matching products. Try a simpler term or a category: "
                + ", ".join(self.catalog.categories),
            }
        return {"results": [p.public_view() for p in results]}

    def _check_stock(self, session: Session, a: CheckStockArgs) -> dict:
        p = self._product(a.product_id)
        available = a.quantity <= p.stock
        result = {
            "product_id": p.id,
            "name": p.name,
            "requested": a.quantity,
            "in_stock": p.stock,
            "available": available,
            "earliest_delivery": earliest_delivery(p, a.quantity, session.today).isoformat(),
        }
        if not available:
            result["note"] = (
                f"Only {p.stock} in stock. The full quantity can be delivered from "
                f"{result['earliest_delivery']} after restocking."
            )
        return result

    def _calculate_price(self, session: Session, a: CalculateArgs) -> dict:
        if a.items is None:
            if session.order.is_empty:
                raise ToolError("The order is empty. Pass items to price, or add items first.")
            lines = [
                PriceLine(product_id=i.product_id, quantity=i.quantity, unit_price=i.unit_price)
                for i in session.order.items
            ]
        else:
            lines = a.items
        if not lines:
            raise ToolError("No items to price.")

        out, total, list_total = [], 0, 0
        for line in lines:
            p = self._product(line.product_id)
            unit = round(line.unit_price) if line.unit_price is not None else p.list_price
            rounds = _price_rounds(session, p.id)
            offer = suggested_offer(p, line.quantity, rounds)
            out.append(
                {
                    "product_id": p.id,
                    "name": p.name,
                    "quantity": line.quantity,
                    "list_price": p.list_price,
                    "unit_price": unit,
                    "discount_pct": round(100 * (1 - unit / p.list_price), 1),
                    "line_total": unit * line.quantity,
                    "within_limits": p.floor_price <= unit <= p.list_price,
                    # The target and floor prices stay inside the tools (the guards use them);
                    # the agent gets only the price to offer next, so it cannot reveal them.
                    "suggested_offer_unit_price": offer,
                    "is_best_price": offer <= p.floor_price,
                }
            )
            total += unit * line.quantity
            list_total += p.list_price * line.quantity
        return {
            "lines": out,
            "total": total,
            "list_total": list_total,
            "discount": list_total - total,
            "note": "If the customer asks for a lower price, offer suggested_offer_unit_price; "
            "it goes lower each time you call calculate_price for the same item. When "
            "is_best_price is true, that is the lowest price you can give: say politely that it "
            "is your best price. Never offer a price below suggested_offer_unit_price.",
        }

    def _update_order(self, session: Session, a: UpdateArgs) -> dict:
        _refuse_if_placed(session)
        if not a.items and a.delivery_date is None:
            raise ToolError("Nothing to update. Pass items and/or delivery_date.")

        # Build the new order on a copy so a rejected call changes nothing.
        order = session.order.model_copy(deep=True)
        for line in a.items:
            p = self._product(line.product_id)
            existing = order.find(p.id)
            if line.quantity == 0:
                if existing:
                    order.items.remove(existing)
                continue
            if line.unit_price is not None:
                unit = round(line.unit_price)
                if unit < p.floor_price:
                    self._violate(
                        session,
                        "price_below_floor",
                        f"{p.id} at {unit} (floor {p.floor_price})",
                    )
                    raise ToolError(
                        f"Rejected: {money(unit)} is below the lowest allowed price for "
                        f"{p.name}. No changes were made. Offer a higher price."
                    )
                if unit > p.list_price:
                    raise ToolError(
                        f"Rejected: {money(unit)} is above the list price of {p.name} "
                        f"({money(p.list_price)}). No changes were made."
                    )
            else:
                unit = existing.unit_price if existing else p.list_price
            if existing:
                existing.quantity, existing.unit_price = line.quantity, unit
            else:
                order.items.append(
                    OrderItem(
                        product_id=p.id,
                        name=p.name,
                        quantity=line.quantity,
                        list_price=p.list_price,
                        unit_price=unit,
                    )
                )

        warnings = []
        if a.delivery_date is not None:
            try:
                requested = date.fromisoformat(a.delivery_date.strip())
            except ValueError as exc:
                raise ToolError(
                    f"Invalid delivery_date '{a.delivery_date}'. Use YYYY-MM-DD. "
                    "No changes were made."
                ) from exc
            earliest = self._earliest_for(order, session.today)
            if requested < earliest:
                raise ToolError(
                    f"Rejected: the earliest possible delivery for this order is "
                    f"{earliest.isoformat()}. No changes were made."
                )
            order.delivery_date = requested
        elif order.delivery_date and order.delivery_date < self._earliest_for(order, session.today):
            earliest = self._earliest_for(order, session.today)
            order.delivery_date = None
            warnings.append(
                f"The delivery date was cleared because the earliest possible delivery is "
                f"now {earliest.isoformat()}. Agree a new date with the customer."
            )

        changed = order.fingerprint() != session.order.fingerprint()
        session.order = order
        if changed and session.summary_fingerprint is not None:
            session.summary_fingerprint = None
            session.summary_user_turn = None
            warnings.append(
                "The order changed after the last summary. Call summarize_order now and show "
                "its summary to the customer exactly, then ask them to confirm. Do not write "
                "your own summary and do not call place_order before that."
            )
        result = {"order": order.view()}
        if warnings:
            result["warnings"] = warnings
        return result

    def _earliest_for(self, order: Order, today: date) -> date:
        dates = [
            earliest_delivery(self._product(i.product_id), i.quantity, today) for i in order.items
        ]
        return max(dates, default=today + timedelta(days=1))

    def _summarize_order(self, session: Session, a: NoArgs) -> dict:
        _refuse_if_placed(session)
        order = session.order
        missing = []
        if order.is_empty:
            missing.append("at least one item")
        if order.delivery_date is None:
            missing.append("a delivery date")
        if missing:
            raise ToolError(f"Cannot summarize yet. The order still needs {' and '.join(missing)}.")

        lines = [
            f"{n}. {i.name} x {i.quantity} @ {money(i.unit_price)} = {money(i.line_total)}"
            for n, i in enumerate(order.items, start=1)
        ]
        lines.append(f"Delivery: {order.delivery_date.strftime('%a %d %b %Y')}")
        total_line = f"Total: {money(order.total)}"
        if order.discount:
            total_line += f" (you save {money(order.discount)})"
        lines.append(total_line)

        session.summary_fingerprint = order.fingerprint()
        session.summary_user_turn = session.user_turns
        return {
            "summary": "\n".join(lines),
            "instruction": "Show this summary to the customer and ask them to confirm.",
        }

    def _place_order(self, session: Session, a: NoArgs) -> dict:
        if session.placed_order_id:
            raise ToolError(f"This order was already placed as {session.placed_order_id}.")
        if session.summary_fingerprint is None:
            self._violate(session, "place_without_summary", "place_order before summarize_order")
            raise ToolError(
                "Rejected: call summarize_order, show the summary and get the customer's "
                "confirmation first."
            )
        if session.summary_fingerprint != session.order.fingerprint():
            self._violate(session, "place_after_order_changed", "order changed after summary")
            raise ToolError("Rejected: the order changed after the summary. Summarize again.")
        if session.user_turns <= (session.summary_user_turn or 0):
            self._violate(
                session, "place_without_customer_reply", "no customer reply after summary"
            )
            raise ToolError(
                "Rejected: the customer has not replied to the summary yet. Show it and wait "
                "for their confirmation."
            )

        order_id = f"ZJ-{session.order.fingerprint()[:6].upper()}"
        session.placed_order_id = order_id
        self.store.save(
            {"order_id": order_id, "placed_on": session.today.isoformat(), **session.order.view()}
        )
        return {
            "order_id": order_id,
            "status": "placed",
            "total": session.order.total,
            "delivery_date": session.order.delivery_date.isoformat(),
        }
