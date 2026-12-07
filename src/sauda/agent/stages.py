"""Conversation stage, derived from events instead of being chosen by the model."""

from typing import Literal

from sauda.tools import Session

Stage = Literal["greeting", "needs", "negotiation", "summary", "confirmation", "placed"]
STAGES: list[Stage] = ["greeting", "needs", "negotiation", "summary", "confirmation", "placed"]


def stage_of(session: Session) -> Stage:
    if session.placed_order_id:
        return "placed"
    summary_valid = (
        session.summary_fingerprint is not None
        and session.summary_fingerprint == session.order.fingerprint()
    )
    if summary_valid:
        # Summary was shown this turn, or the customer has since replied to it.
        if session.user_turns > (session.summary_user_turn or 0):
            return "confirmation"
        return "summary"
    priced = any(e.name == "calculate_price" and e.ok for e in session.events)
    if not session.order.is_empty and (priced or session.order.discount > 0):
        return "negotiation"
    if session.events or not session.order.is_empty:
        return "needs"
    return "greeting"
