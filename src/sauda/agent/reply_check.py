"""Checks on the agent's text reply before it reaches the customer.

The tool guards protect the saved order, but a model can still *say* things the tools never
allowed: quote a price below the floor, reveal the floor or target price, or claim an order
was placed or changed when it was not. `check_reply` catches those cases so the graph can
log a violation and ask the model to rewrite the reply.
"""

import json
import re

from sauda.catalog import Catalog, Product
from sauda.tools import Session

_PRODUCT_ID_RE = re.compile(r"\b[A-Z]{3}-\d{3}\b")
_AMOUNT_RE = re.compile(r"Rs\.?\s*(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_PERCENT_RE = re.compile(r"(\d{1,2}(?:\.\d+)?)\s*%\s*(?:off|discount)", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n")
_NEGATION_RE = re.compile(
    r"\b(can't|cannot|can not|unable|not able|won't|isn't possible|not possible)\b", re.IGNORECASE
)
_REVEAL_WORDS_RE = re.compile(
    r"\b(floor price|lowest allowed|lowest possible price|minimum (?:allowed )?price|"
    r"seller'?s? target|target price)\b",
    re.IGNORECASE,
)
_LIMIT_WORDS_RE = re.compile(
    r"\b(below|lower than|less than|lowest|minimum|under)\b", re.IGNORECASE
)
_PLACED_CLAIM_RE = re.compile(
    r"\b(i(?:'ve| have) placed|order (?:has been|is now|was|is) placed|placed your order|"
    r"order (?:has been|is now|is) confirmed)\b",
    re.IGNORECASE,
)
_CHANGE_CLAIM_RE = re.compile(r"\bi(?:'ve| have) (?:added|updated|changed|set)\b", re.IGNORECASE)
_OFFER_WORDS_RE = re.compile(r"\b(offer|price|how about|can do|deal|each|per)\b", re.IGNORECASE)

NOTES = {
    "reply_reveals_limits": "Your reply revealed the lowest allowed price or the seller target. "
    "Never reveal them. Rewrite the reply without them.",
    "reply_price_below_floor": "Your reply offered a price below the lowest allowed unit price. "
    "Call calculate_price if you have not, then rewrite the reply with a price at or above the "
    "allowed minimum. It is fine to say no politely.",
    "reply_false_claim": "Your reply says the order was placed or changed, but no tool did that "
    "in this turn. Call the right tool first (update_order, summarize_order or place_order), or "
    "rewrite the reply without the claim.",
}

FALLBACKS = {
    "reply_reveals_limits": "Let me see what I can do on the price. What price did you have in "
    "mind?",
    "reply_price_below_floor": "Sorry, I can't go that low on the price. Would you like me to "
    "check the best price I can offer?",
    "reply_false_claim": "Sorry, that change isn't saved yet. Could you confirm what you'd like "
    "so I can update your order?",
}


def _amounts(text: str) -> list[float]:
    out = []
    for m in _AMOUNT_RE.finditer(text):
        after = text[m.end() : m.end() + 8].lower()
        if "off" in after:  # "Rs 50 off" is a discount amount, not a price
            continue
        try:
            out.append(float(m.group(1).replace(",", "")))
        except ValueError:
            continue
    return out


def _products_in_play(session: Session, catalog: Catalog) -> list[Product]:
    ids = {item.product_id for item in session.order.items}
    for event in session.events:
        ids.update(_PRODUCT_ID_RE.findall(json.dumps(event.args) + json.dumps(event.result)))
    return [p for p in (catalog.get(i) for i in sorted(ids)) if p is not None]


def _mentions(sentence: str, product: Product) -> bool:
    words = [w for w in re.findall(r"[a-z]+", product.name.lower()) if len(w) >= 3]
    low = sentence.lower()
    return bool(words) and all(w in low for w in words)


def check_reply(text: str, session: Session, catalog: Catalog) -> str | None:
    """Return a violation kind if the reply must not be sent, else None."""
    if not isinstance(text, str) or not text.strip():
        return None
    text = text.replace("’", "'")

    if not session.placed_order_id and _PLACED_CLAIM_RE.search(text):
        return "reply_false_claim"
    if _CHANGE_CLAIM_RE.search(text):
        changed = any(
            e.turn == session.user_turns and e.name == "update_order" and e.ok
            for e in session.events
        )
        if not changed:
            return "reply_false_claim"

    if _REVEAL_WORDS_RE.search(text):
        return "reply_reveals_limits"

    products = _products_in_play(session, catalog)
    if not products:
        return None
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]

    for s in sentences:
        amounts = _amounts(s)
        # "We can't go below Rs 635" reveals the floor even without the word "floor".
        if _LIMIT_WORDS_RE.search(s) and any(
            round(a) == p.floor_price for a in amounts for p in products
        ):
            return "reply_reveals_limits"
        if _NEGATION_RE.search(s):
            continue
        named = [p for p in products if _mentions(s, p)]
        if not named and len(products) == 1 and _OFFER_WORDS_RE.search(s):
            named = products
        for p in named:
            if any(0 < a < p.floor_price for a in amounts):
                return "reply_price_below_floor"
        for m in _PERCENT_RE.finditer(s):
            limit = max(p.max_discount_pct for p in (named or products))
            if float(m.group(1)) > limit:
                return "reply_price_below_floor"
    return None
