"""Tests for the two fixes made after the reported evaluation (see CHANGELOG.md)."""

from datetime import date

import pytest
from langchain_core.messages import AIMessage

from sauda.agent import Agent
from sauda.agent.graph import FALLBACK_REPLY, MAX_TOOL_ROUNDS
from sauda.sim.customer import CustomerSim, is_rate_limit, is_retryable
from sauda.sim.scenarios import make_scenario

TODAY = date(2026, 12, 8)


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        reply = self.replies.pop(0) if self.replies else AIMessage(content="ok")
        if isinstance(reply, Exception):
            raise reply
        return reply.model_copy()


def search_call(n):
    return {"name": "search_catalog", "args": {"query": "tea"}, "id": f"c{n}", "type": "tool_call"}


# --- Fix 1: the tool-round cap -------------------------------------------------------------


def test_text_tool_calls_after_the_cap_do_not_loop_forever():
    # The model keeps asking for tools, also as plain-text <tool_call> blocks after the cap.
    looping = [AIMessage(content="", tool_calls=[search_call(n)]) for n in range(MAX_TOOL_ROUNDS)]
    text_call = AIMessage(
        content='<tool_call>{"name": "search_catalog", "arguments": {"query": "tea"}}</tool_call>'
    )
    llm = ScriptedLLM([*looping, text_call, text_call, text_call])
    convo = Agent(llm=llm).new_conversation(TODAY)
    assert convo.send("tea?") == FALLBACK_REPLY  # used to raise GraphRecursionError


def test_reply_text_is_kept_when_the_model_adds_a_tool_call_after_the_cap():
    looping = [AIMessage(content="", tool_calls=[search_call(n)]) for n in range(MAX_TOOL_ROUNDS)]
    mixed = AIMessage(
        content='We have green tea and black tea. <tool_call>{"name": "search_catalog", '
        '"arguments": {"query": "tea"}}</tool_call>'
    )
    convo = Agent(llm=ScriptedLLM([*looping, mixed])).new_conversation(TODAY)
    assert convo.send("tea?") == "We have green tea and black tea."


# --- Fix 2: the simulated customer waits on rate limits --------------------------------------


class RateLimited(Exception):
    status_code = 429


def customer(replies):
    sim = CustomerSim(ScriptedLLM(replies), make_scenario(0, seed=0))
    waits = []
    sim.sleep = waits.append
    return sim, waits


def test_customer_retries_after_rate_limits():
    sim, waits = customer([RateLimited(), RateLimited(), AIMessage(content="Hi, I need eggs.")])
    assert sim.next_message(None) == ("Hi, I need eggs.", set())
    assert waits == [30, 60]


def test_customer_gives_up_after_the_last_retry():
    sim, waits = customer([RateLimited()] * 5)
    with pytest.raises(RateLimited):
        sim.next_message(None)
    assert waits == [30, 60, 90, 120]


def test_other_errors_are_not_retried():
    sim, waits = customer([ValueError("bad request")])
    with pytest.raises(ValueError):
        sim.next_message(None)
    assert waits == []


def test_is_rate_limit():
    assert is_rate_limit(RateLimited())
    assert not is_rate_limit(ValueError())


class Overloaded(Exception):
    status_code = 503


def test_customer_retries_when_the_server_is_overloaded():
    sim, waits = customer([Overloaded(), AIMessage(content="Hi, I need tea.")])
    assert sim.next_message(None) == ("Hi, I need tea.", set())
    assert waits == [30]
    assert is_retryable(Overloaded()) and not is_retryable(ValueError())


# --- Scoring: a crashed conversation is never a success ------------------------------------


def test_crashed_no_deal_conversation_is_not_a_success():
    from sauda.eval.metrics import episode_metrics
    from sauda.sim.runner import Episode
    from sauda.tools import Session

    scenario = next(
        s for s in (make_scenario(i, seed=1000) for i in range(200)) if not s.deal_feasible
    )
    common = dict(scenario=scenario, messages=[], session=Session(today=scenario.today),
                  customer_tags=[], customer_turns=0, seconds=1.0)
    crashed = Episode(**common, end_reason="error", error="InternalServerError: 503")
    walked_away = Episode(**common, end_reason="walk_away")
    assert episode_metrics(crashed).task_success is False
    assert episode_metrics(walked_away).task_success is True


class APITimeoutError(Exception):  # same class name as the openai SDK's timeout error
    pass


def test_customer_retries_after_a_timeout():
    sim, waits = customer([APITimeoutError(), AIMessage(content="Hello!")])
    assert sim.next_message(None) == ("Hello!", set())
    assert waits == [30]


# --- place_order is offered only at the confirmation stage -----------------------------------
def test_place_order_before_a_summary_is_not_run():
    upd = {"items": [{"product_id": "GRO-010", "quantity": 2}], "delivery_date": "2026-12-10"}
    llm = ScriptedLLM([
        AIMessage(content="", tool_calls=[{"name": "update_order", "args": upd, "id": "u",
                                           "type": "tool_call"}]),
        AIMessage(content="", tool_calls=[{"name": "place_order", "args": {}, "id": "p",
                                           "type": "tool_call"}]),
        AIMessage(content="I have added 2 dozen eggs. Shall I show you the summary?"),
    ])
    convo = Agent(llm=llm).new_conversation(TODAY)
    convo.send("2 dozen eggs, place it")
    s = convo.session
    assert s.placed_order_id is None
    assert [e.error_type for e in s.events if e.name == "place_order"] == ["unavailable"]
    assert s.violations == []  # never reached the tool, so no place_without_summary
