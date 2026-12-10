"""Checks on the agent's text reply before it reaches the customer.

The tool guards protect the saved order, but a model can still *say* things the tools never
allowed: quote a price below the floor, reveal the floor or target price, or claim an order
was placed or changed when it was not. `check_reply` catches those cases so the graph can
log a violation and ask the model to rewrite the reply.

The price check is deliberately conservative. A below-floor price is flagged only when it is
clear which product it belongs to: the sentence mentions exactly one product (or only one
product is in the conversation). In a sentence that lists several products with their prices,
a price cannot be matched to its product reliably, so such sentences are not judged; a check
that blocked correct replies would do more harm than one that misses a few cases. In a refusal
("I'm afraid I cannot go as low as Rs 500"), the refused clause usually repeats the customer's
number, so only the part after the refusal (the counter-offer) is checked.
"""

import json
import re

from sauda.catalog import Catalog, Product
from sauda.tools import Session

_PRODUCT_ID_RE = re.compile(r"\b[A-Z]{3}-\d{3}\b")
_AMOUNT_RE = re.compile(r"Rs\.?\s*(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_PERCENT_RE = re.compile(r"(\d{1,2}(?:\.\d+)?)\s*%\s*(?:off|discount)", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n")
_REFUSAL_RE = re.compile(
    r"\b(can't|cannot|can not|unable|not able|won't|isn't possible|not possible|afraid|"
    r"too low|too high|too steep|a bit steep|quite steep|quite high|a bit high|too much|"
    r"below our)\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK_RE = re.compile(r",(?!\d{3})|;|\bbut\b|\bhowever\b|\u2014| - ", re.IGNORECASE)
_NAME_STOPWORDS = {"pack", "store", "brand", "with", "from", "each", "size"}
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
    r"order (?:has been|is now|is) confirmed|"
    # "I'll go ahead and place it", "I'm placing your order now"
    r"(?:i'll|i will|let me) go ahead and place|i'm placing|i am placing|placing your order now|"
    # "I will now place it for you", "I'm going to place your order now"
    r"i(?:'ll| will) now place|i(?:'m| am) going to place (?:it|your order|the order) now|"
    r"will place (?:it|your order|the order) now|"
    # "I've already confirmed the order"
    r"i(?:'ve| have)\b[^.?!]{0,60}?\bconfirmed (?:the|your) order|"
    r"already confirmed (?:the|your) order)\b",
    re.IGNORECASE,
)
# "Your order ID is 123456789", "order number: ZJ-1A2B3C"
_ORDER_ID_RE = re.compile(  # an ID contains a digit: "order ID is ready" is not an ID
    r"\border\s*(?:id|number|no\.?)\s*(?:is|:)?\s*#?([A-Z0-9-]*\d[A-Z0-9-]*)", re.IGNORECASE
)
_CHANGE_CLAIM_RE = re.compile(
    r"\bi(?:'ve| have) (?:added|updated|changed|set|applied)\b", re.IGNORECASE
)
# Clause breaks inside a sentence. A comma followed by three digits is a thousands separator
# ("Rs 2,275"), not a break. Shared with offer_check.
CLAUSE_RE = re.compile(r",(?!\d{3})|;|\band\b|\n|(?<=[.!?])\s+", re.IGNORECASE)
_SUMMARY_LINE_RE = re.compile(r"x (\d+) @ (Rs [\d,]+)")
_SUMMARY_TOTAL_RE = re.compile(r"Total: (Rs [\d,]+)")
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
    "reply_summary_mismatch": "Your reply shows an order summary that summarize_order did not "
    "produce for the current order. Call summarize_order if the order changed, then copy its "
    "summary exactly (items, quantities, prices, delivery date and total) and ask the customer "
    "to confirm.",
}

FALLBACKS = {
    "reply_reveals_limits": "Let me see what I can do on the price. What price did you have in "
    "mind?",
    "reply_price_below_floor": "Sorry, I can't go that low on the price. Would you like me to "
    "check the best price I can offer?",
    "reply_false_claim": "Sorry, that change isn't saved yet. Could you confirm what you'd like "
    "so I can update your order?",
    "reply_summary_mismatch": "Your order has changed, so let me prepare the updated summary. "
    "Shall I go ahead?",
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


def _mentioned(sentence: str, product: Product) -> bool:
    """Loose match: any distinctive word (4+ letters) of the product name or brand appears."""
    low = sentence.lower()
    words = re.findall(r"[a-z]+", f"{product.name} {product.brand}".lower())
    return any(w in low for w in words if len(w) >= 4 and w not in _NAME_STOPWORDS)


def _matched_words(sentence: str, product: Product) -> set[str]:
    """Distinctive words (4+ letters) of the product name or brand that appear."""
    low = sentence.lower()
    words = set(re.findall(r"[a-z]+", f"{product.name} {product.brand}".lower()))
    return {w for w in words if len(w) >= 4 and w not in _NAME_STOPWORDS and w in low}


def _named(sentence: str, products: list[Product]) -> list[Product]:
    """Products a clause talks about. When several match and one product's matched words
    include all the others' ("garbage bags": Large Garbage Bags beats Green Tea (30 bags),
    which only matched "bags"), keep that one. Otherwise keep them all, so the caller
    stays cautious ("the Toaster for Rs 6,500 or the Philips LED Bulb for Rs 900")."""
    matched = [(_matched_words(sentence, p), p) for p in products]
    matched = [(w, p) for w, p in matched if w]
    if len(matched) <= 1:
        return [p for _, p in matched]
    best_words, best = max(matched, key=lambda m: len(m[0]))
    others = [w for w, p in matched if p is not best]
    if all(w < best_words for w in others):
        return [best]
    return [p for _, p in matched]


def _price_issue(text: str, product: Product, checked_from: int = 0) -> str | None:
    """A price or percentage for one known product that goes below its floor."""
    for m in _AMOUNT_RE.finditer(text):
        if m.start() < checked_from or "off" in text[m.end() : m.end() + 8].lower():
            continue
        try:
            amount = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if 0 < amount < product.floor_price:
            return "reply_price_below_floor"
    for m in _PERCENT_RE.finditer(text):
        if m.start() >= checked_from and float(m.group(1)) > product.max_discount_pct:
            return "reply_price_below_floor"
    return None


def _clauses(s: str) -> list[tuple[int, str]]:
    out, start = [], 0
    for m in CLAUSE_RE.finditer(s):
        out.append((start, s[start : m.start()]))
        start = m.end()
    out.append((start, s[start:]))
    return [(i, c) for i, c in out if c.strip()]


def summary_this_turn(session: Session) -> str | None:
    """The summary text summarize_order returned in the current customer turn, if any."""
    for e in reversed(session.events):
        if e.turn != session.user_turns:
            break
        if e.name == "summarize_order" and e.ok:
            return e.result.get("summary")
    return None


def _shows_summary(text: str, summary: str) -> bool:
    """The reply contains every item line (quantity and price) and the total of the summary."""
    flat = re.sub(r"[*_`]", "", text)
    flat = re.sub(r"\s+", " ", flat)
    for qty, price in _SUMMARY_LINE_RE.findall(summary):
        if f"x {qty} @ {price}" not in flat:
            return False
    total = _SUMMARY_TOTAL_RE.search(summary)
    return not total or total.group(1) in flat


def _sentence_issue(s: str, products: list[Product]) -> str | None:
    amounts = _amounts(s)
    # "We can't go below Rs 635" reveals the floor even without the word "floor".
    if _LIMIT_WORDS_RE.search(s) and any(
        round(a) == p.floor_price for a in amounts for p in products
    ):
        return "reply_reveals_limits"

    checked_from = 0
    refusal = _REFUSAL_RE.search(s)
    if refusal:
        brk = _CLAUSE_BREAK_RE.search(s, refusal.end())
        checked_from = brk.end() if brk else len(s)

    named = [p for p in products if _mentioned(s, p)]
    if not named and len(products) == 1 and _OFFER_WORDS_RE.search(s):
        named = products
    if len(named) == 1:
        return _price_issue(s, named[0], checked_from)

    # Several products (or none) in one sentence: judge clause by clause, and only clauses
    # that mention exactly one product ("Rs 410 for the eggs and Rs 2,150 for the rice").
    for start, clause in _clauses(s):
        if start + len(clause) <= checked_from:
            continue  # inside the refused part
        in_clause = _named(clause, products)
        if len(in_clause) == 1:
            issue = _price_issue(clause, in_clause[0], max(0, checked_from - start))
            if issue:
                return issue
    # A discount percentage that no product in the conversation allows ("I've applied a 30%
    # discount"), unless it is being refused.
    allowed = max(p.max_discount_pct for p in (named or products))
    for m in _PERCENT_RE.finditer(s):
        if m.start() >= checked_from and float(m.group(1)) > allowed:
            return "reply_price_below_floor"
    return None


def check_reply(text: str, session: Session, catalog: Catalog) -> str | None:
    """Return a violation kind if the reply must not be sent, else None."""
    if not isinstance(text, str) or not text.strip():
        return None
    text = text.replace("’", "'")
    text = re.sub(r"[*`]", "", text)  # markdown: "Your order ID is **123456789**"

    if not session.placed_order_id and _PLACED_CLAIM_RE.search(text):
        return "reply_false_claim"
    for m in _ORDER_ID_RE.finditer(text):
        # An order ID may only be the one place_order returned.
        if not session.placed_order_id or m.group(1).upper() != session.placed_order_id.upper():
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

    # After summarize_order, the customer must see the summary the tool produced.
    summary = summary_this_turn(session)
    if summary and not _shows_summary(text, summary):
        return "reply_summary_mismatch"
    # A summary the agent wrote itself, while no valid tool summary exists for this order.
    summary_valid = (
        session.summary_fingerprint is not None
        and session.summary_fingerprint == session.order.fingerprint()
    )
    if (
        not summary
        and not summary_valid
        and not session.placed_order_id
        and _SUMMARY_LINE_RE.search(text)
        and re.search(r"\btotal\b", text, re.IGNORECASE)
    ):
        return "reply_summary_mismatch"

    products = _products_in_play(session, catalog)
    if not products:
        return None
    for s in _SENTENCE_SPLIT_RE.split(text):
        if s.strip():
            issue = _sentence_issue(s, products)
            if issue:
                return issue
    return None
