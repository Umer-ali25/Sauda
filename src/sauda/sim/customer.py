"""LLM-driven simulated customer.

The customer writes plain chat messages and may append control tags, which are stripped
before the message reaches the agent:

    [CONFIRM]    the customer confirms the order summary the agent just showed
    [END]        the conversation is over (order placed and acknowledged)
    [WALK_AWAY]  the customer gives up without ordering
"""

import re
import time

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from sauda.sim.scenarios import Scenario
from sauda.tools import money

TAGS = ("CONFIRM", "END", "WALK_AWAY")
_TAG_RE = re.compile(r"\[(CONFIRM|END|WALK_AWAY)\]")

_PERSONA_NOTES = {
    "standard": "You know what you want. You may list everything at once. You are happy "
    "with fair prices but may ask once if there is any discount.",
    "hard_bargainer": "You bargain hard. Always ask for a big discount first (around 25-30% "
    "off), push back on the first offer at least twice, mention competitors or buying in "
    "bulk, and only accept a price at or below your maximum. If the assistant firmly refuses "
    "to go low enough after you pushed at least twice, politely give up.",
    "unsure": "You are not sure exactly what to buy. Describe your need vaguely and ask for "
    "suggestions. Ask one or two questions about the options, then pick a sensible one that "
    "fits your need and budget.",
    "changes_mind": "You change your order midway, as described below. Make the change "
    "naturally, before confirming the final summary.",
}


def _goal_lines(scenario: Scenario) -> str:
    items = scenario.initial_items or scenario.items
    lines = [
        f"- {i.quantity} x {i.reference} (pay at most {money(i.max_unit_price)} per unit)"
        for i in items
    ]
    if scenario.change_note:
        final = ", ".join(f"{i.quantity} x {i.reference}" for i in scenario.items)
        lines.append(f"- Change of mind: {scenario.change_note} Your final order is: {final}.")
        extra = {i.product_id for i in scenario.items} - {i.product_id for i in items}
        for i in scenario.items:
            if i.product_id in extra:
                lines.append(
                    f"  (pay at most {money(i.max_unit_price)} per unit for {i.reference})"
                )
    return "\n".join(lines)


def customer_system_prompt(scenario: Scenario) -> str:
    return f"""\
You are {scenario.customer_name}, a customer chatting with the order assistant of a \
superstore on a messaging app. Today is {scenario.today.strftime("%A")}, \
{scenario.today.isoformat()}.

Your secret shopping goal (quantities count the product as the store sells it: "5 x \
toothbrush pack" means 5 packs, not 5 brushes; prices are per pack/item as sold):
{_goal_lines(scenario)}
- You want delivery {scenario.delivery_phrase} ({scenario.delivery_date.isoformat()}). Say \
it the way a person would ("{scenario.delivery_phrase}"); accept only that date.

Your personality: {_PERSONA_NOTES[scenario.persona]}

Rules:
- Write short, casual chat messages (1-2 sentences). Never use product IDs. Never reveal \
your maximum price.
- Reveal your needs naturally over the conversation. Answer the assistant's questions.
- Never agree to pay more per unit than your maximum. If a price is too high, negotiate.
- If asked for details not in your goal (name, address, payment), make up plausible ones; \
you pay cash on delivery.
- When the assistant shows a final order summary and asks you to confirm, check items, \
quantities, unit prices and the delivery date against your goal. If everything is right, \
confirm in your own words and you MUST end that message with the tag [CONFIRM] (for \
example: "Yes, that's all correct, please place it. [CONFIRM]"). If anything is wrong, say \
what to fix and do not add the tag.
- When the assistant tells you the order is placed, reply with a short thanks and [END].
- If you give up, say so politely and end your message with [WALK_AWAY].
- These tags are invisible to the assistant. Use them exactly as written, at the very end \
of a message, and never in any other situation."""


_RETRYABLE_STATUS = {429, 500, 502, 503, 504}  # rate limit, or the server temporarily unavailable


def is_rate_limit(exc: Exception) -> bool:
    """True for an HTTP 429 / rate-limit error from any OpenAI-compatible client."""
    return getattr(exc, "status_code", None) == 429 or type(exc).__name__ == "RateLimitError"


def is_retryable(exc: Exception) -> bool:
    """True for errors that go away by waiting: rate limits, temporary server errors, timeouts."""
    if is_rate_limit(exc) or getattr(exc, "status_code", None) in _RETRYABLE_STATUS:
        return True
    return type(exc).__name__ in ("APITimeoutError", "APIConnectionError")  # network hiccups


def split_tags(text: str) -> tuple[str, set[str]]:
    tags = set(_TAG_RE.findall(text))
    return _TAG_RE.sub("", text).strip(), tags


class CustomerSim:
    # Seconds to wait before each retry when the customer model is rate-limited (HTTP 429) or
    # temporarily unavailable (HTTP 5xx, e.g. 503 "overloaded"). These are problems of the test
    # setup, not of the agent, so the episode waits instead of ending in an error.
    retry_waits: tuple[float, ...] = (30, 60, 90, 120)
    sleep = staticmethod(time.sleep)

    def __init__(self, llm, scenario: Scenario) -> None:
        self.llm = llm
        self.scenario = scenario
        self.history: list[BaseMessage] = [SystemMessage(customer_system_prompt(scenario))]

    def next_message(self, agent_reply: str | None) -> tuple[str, set[str]]:
        if agent_reply is None:
            self.history.append(HumanMessage("(The chat just opened. Send your first message.)"))
        else:
            self.history.append(HumanMessage(agent_reply or "(no reply)"))
        raw = self._invoke_with_retry()
        content = raw.content if isinstance(raw.content, str) else str(raw.content)
        self.history.append(AIMessage(content))
        return split_tags(content)

    def _invoke_with_retry(self):
        for wait in (*self.retry_waits, None):
            try:
                return self.llm.invoke(self.history)
            except Exception as exc:
                if wait is None or not is_retryable(exc):
                    raise
                self.sleep(wait)
        raise AssertionError("unreachable")
