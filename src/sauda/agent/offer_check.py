"""Check that prices the agent offered in its replies were saved before the order is summarized.

A small model often negotiates in words ("I can do the eggs for Rs 425") and then calls
`update_order` without `unit_price`, so the order keeps the list price and the summary shows
a higher total than the customer agreed to. Before `summarize_order` runs, the graph calls
`unsaved_offers`; if an offered price for an item in the order is lower than the saved price
(and not below the floor), the summary is held back once and the model is asked to save the
price first.

Offers are read clause by clause ("the eggs for Rs 430 and the rice for Rs 2,275" has two
clauses). A clause counts only if it mentions exactly one product of the order; clauses that
refuse a price ("I can't go as low as Rs 400") are skipped.
"""

import re

from langchain_core.messages import AIMessage, BaseMessage

from sauda.agent.reply_check import _AMOUNT_RE, _REFUSAL_RE, CLAUSE_RE, _mentioned
from sauda.catalog import Catalog
from sauda.tools import Session

_CLAUSE_RE = CLAUSE_RE  # same clause splitting as the reply check


def _first_amount(clause: str) -> float | None:
    for m in _AMOUNT_RE.finditer(clause):
        if "off" in clause[m.end() : m.end() + 8].lower():
            continue
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            continue
    return None


def offered_prices(messages: list[BaseMessage], session: Session, catalog: Catalog) -> dict:
    """Latest unit price offered in the agent's replies, per product in the order."""
    products = [p for p in (catalog.get(i.product_id) for i in session.order.items) if p]
    offers: dict[str, float] = {}
    for m in messages:
        if not isinstance(m, AIMessage) or not isinstance(m.content, str):
            continue
        for clause in _CLAUSE_RE.split(m.content.replace("’", "'")):
            if not clause or not clause.strip() or _REFUSAL_RE.search(clause):
                continue
            named = [p for p in products if _mentioned(clause, p)]
            if len(named) != 1:
                continue
            amount = _first_amount(clause)
            if amount is not None:
                offers[named[0].id] = amount
    return offers


def unsaved_offers(messages: list[BaseMessage], session: Session, catalog: Catalog) -> list:
    """Items whose offered price (at or above the floor) is lower than the saved price."""
    offers = offered_prices(messages, session, catalog)
    out = []
    for item in session.order.items:
        product = catalog.get(item.product_id)
        offer = offers.get(item.product_id)
        if product and offer is not None and product.floor_price <= offer < item.unit_price:
            out.append((item, round(offer)))
    return out


def unsaved_offer_note(unsaved: list) -> str:
    parts = [
        f"{item.name} ({item.product_id}) at Rs {offer:,} but the order has Rs {item.unit_price:,}"
        for item, offer in unsaved
    ]
    return (
        "Not summarized yet: you offered " + "; ".join(parts) + ". If the customer agreed to "
        "these prices, call update_order with those unit_price values first, then "
        "summarize_order. If they did not agree, call summarize_order again."
    )
