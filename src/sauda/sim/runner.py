"""Run one agent-vs-simulated-customer episode."""

import time
import traceback
from typing import Literal

from pydantic import BaseModel

from sauda.agent import Agent
from sauda.sim.customer import CustomerSim
from sauda.sim.scenarios import Scenario
from sauda.tools import Session

MAX_CUSTOMER_TURNS = 18

EndReason = Literal["end", "walk_away", "max_turns", "error"]


class Episode(BaseModel):
    scenario: Scenario
    messages: list[dict]  # agent-side transcript in OpenAI format (system, user, assistant, tool)
    session: Session
    customer_tags: list[list[str]]  # tags per customer turn (index = turn - 1)
    end_reason: EndReason
    error: str | None = None
    customer_turns: int
    seconds: float
    agent_model: str | None = None

    @property
    def confirmed_turns(self) -> set[int]:
        """1-based customer turns whose message carried [CONFIRM]."""
        return {n for n, tags in enumerate(self.customer_tags, start=1) if "CONFIRM" in tags}


def run_episode(
    agent: Agent, customer_llm, scenario: Scenario, max_turns: int = MAX_CUSTOMER_TURNS
) -> Episode:
    convo = agent.new_conversation(scenario.today)
    customer = CustomerSim(customer_llm, scenario)
    tags_log: list[list[str]] = []
    end_reason: EndReason = "max_turns"
    error = None
    reply: str | None = None
    start = time.time()
    try:
        for _ in range(max_turns):
            text, tags = customer.next_message(reply)
            if "END" in tags and convo.session.placed_order_id:
                # Order placed and acknowledged: no need to make the agent answer a thank-you.
                end_reason = "end"
                break
            tags_log.append(sorted(tags))
            reply = convo.send(text or "ok")
            if "WALK_AWAY" in tags:
                end_reason = "walk_away"
                break
            if "END" in tags:
                end_reason = "end"
                break
    except Exception as exc:  # keep the batch running; the episode is marked as failed
        end_reason = "error"
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"
    return Episode(
        scenario=scenario,
        messages=convo.to_openai_messages(),
        session=convo.session,
        customer_tags=tags_log,
        end_reason=end_reason,
        error=error,
        customer_turns=len(tags_log),
        seconds=round(time.time() - start, 1),
    )
