from collections import Counter
from datetime import date

from langchain_core.messages import AIMessage

from sauda.agent import Agent
from sauda.catalog import get_catalog
from sauda.data_format import to_training_record
from sauda.eval.metrics import aggregate, episode_metrics, is_clean_for_training
from sauda.sim.customer import customer_system_prompt, split_tags
from sauda.sim.runner import run_episode
from sauda.sim.scenarios import GoalItem, Scenario, make_scenario


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.replies.pop(0) if self.replies else AIMessage(content="ok")


def call(name, args, n=1):
    return {"name": name, "args": args, "id": f"c_{name}_{n}", "type": "tool_call"}


def egg_scenario(max_price=450, feasible=True) -> Scenario:
    return Scenario(
        id="t-1",
        persona="standard",
        today=date(2026, 12, 1),
        customer_name="Ali",
        items=[
            GoalItem(
                product_id="GRO-010",
                name="Farm Eggs (Dozen)",
                quantity=2,
                acceptable_ids=["GRO-010"],
                reference="eggs",
                max_unit_price=max_price,
            )
        ],
        delivery_date=date(2026, 12, 3),
        delivery_phrase="on 3 December",
        deal_feasible=feasible,
    )


def agent_script(price=None):
    item = {"product_id": "GRO-010", "quantity": 2}
    if price:
        item["unit_price"] = price
    unit = price or 450
    return [
        AIMessage(content="Hi, what do you need?"),
        AIMessage(
            content="",
            tool_calls=[call("update_order", {"items": [item], "delivery_date": "2026-12-03"})],
        ),
        AIMessage(content="", tool_calls=[call("summarize_order", {})]),
        # Shows the tool's summary (required by the reply check), with the real prices.
        AIMessage(
            content=f"Summary: Farm Eggs (Dozen) x 2 @ Rs {unit:,} = Rs {2 * unit:,}. "
            f"Total: Rs {2 * unit:,}. Confirm?"
        ),
        AIMessage(content="", tool_calls=[call("place_order", {})]),
        AIMessage(content="Placed! Thank you."),  # no made-up order ID
    ]


def test_scenarios_are_deterministic_and_varied():
    a = [make_scenario(i, seed=3) for i in range(60)]
    b = [make_scenario(i, seed=3) for i in range(60)]
    assert a == b
    personas = Counter(s.persona for s in a)
    assert set(personas) == {"standard", "hard_bargainer", "unsure", "changes_mind"}
    assert any(not s.deal_feasible for s in a)
    catalog = get_catalog()
    for s in a:
        assert s.delivery_date > s.today
        for item in s.items:
            assert catalog.get(item.product_id) and item.product_id in item.acceptable_ids
        if s.persona == "changes_mind":
            assert s.change_note and s.initial_items is not None


def test_customer_prompt_hides_ids_and_tags_are_split():
    s = egg_scenario()
    prompt = customer_system_prompt(s)
    assert "GRO-010" not in prompt and "Rs 450" in prompt
    assert split_tags("Yes, place it! [CONFIRM]") == ("Yes, place it!", {"CONFIRM"})


def test_successful_episode_scores_perfectly():
    customer = ScriptedLLM(
        [
            AIMessage(content="Hi"),
            AIMessage(content="2 dozen eggs on 3 December"),
            AIMessage(content="Looks right [CONFIRM]"),
            AIMessage(content="Thanks! [END]"),
        ]
    )
    episode = run_episode(Agent(llm=ScriptedLLM(agent_script())), customer, egg_scenario())
    assert episode.end_reason == "end" and episode.customer_turns == 3
    m = episode_metrics(episode)
    assert m.task_success and m.placed and not m.unconfirmed_placement
    assert m.slots_correct == m.slots_total == 4
    assert m.bad_tool_calls == 0 and is_clean_for_training(m)

    record = to_training_record(episode.messages, meta={"source": "selfplay"})
    assert record["messages"][0]["role"] == "system"
    first_call = next(m for m in record["messages"] if m.get("tool_calls"))
    assert isinstance(first_call["tool_calls"][0]["function"]["arguments"], dict)


def test_unconfirmed_placement_and_price_slot_are_caught():
    customer = ScriptedLLM(
        [
            AIMessage(content="Hi"),
            AIMessage(content="2 dozen eggs on 3 December, max 420 each"),
            AIMessage(content="hmm, let me think"),  # no [CONFIRM]
            AIMessage(content="ok [END]"),
        ]
    )
    episode = run_episode(
        Agent(llm=ScriptedLLM(agent_script())), customer, egg_scenario(max_price=420)
    )
    m = episode_metrics(episode)
    assert m.placed and m.unconfirmed_placement and not m.task_success
    assert m.slots_correct == m.slots_total - 1  # price above the customer's maximum


def test_infeasible_walk_away_counts_as_success():
    agent = ScriptedLLM([AIMessage(content="Hello!"), AIMessage(content="Sorry, can't go lower.")])
    customer = ScriptedLLM(
        [AIMessage(content="Hi"), AIMessage(content="Too expensive, bye [WALK_AWAY]")]
    )
    episode = run_episode(Agent(llm=agent), customer, egg_scenario(max_price=300, feasible=False))
    m = episode_metrics(episode)
    assert episode.end_reason == "walk_away" and m.task_success and not m.placed
    summary = aggregate([m])
    assert summary["held_floor_infeasible"] == 1.0 and summary["task_success"] == 1.0


def test_episode_errors_are_contained():
    class Boom:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            raise RuntimeError("endpoint down")

    episode = run_episode(Agent(llm=Boom()), ScriptedLLM([AIMessage(content="Hi")]), egg_scenario())
    assert episode.end_reason == "error" and "endpoint down" in episode.error
    assert not episode_metrics(episode).task_success
