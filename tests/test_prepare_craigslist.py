import copy
import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "prepare_craigslist.py"
_spec = importlib.util.spec_from_file_location("prepare_craigslist", _PATH)
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

BUYER, SELLER = 0, 1


def msg(agent: int, text: str, intent: str = "unknown", price: float | None = None) -> dict:
    return {
        "agent": agent,
        "action": "message",
        "data": text,
        "metadata": {"intent": intent, "price": price},
    }


def marker(agent: int, action: str, price: float | None = None) -> dict:
    data = {"price": price, "sides": ""} if action == "offer" else None
    return {"agent": agent, "action": action, "data": data, "metadata": {"intent": action}}


def make_dialogue(events: list[dict], reward: int = 1, deal: float | None = 85.0) -> dict:
    item = {
        "Category": "bike",
        "Images": [],
        "Price": 100,
        "Description": ["Blue road bike,", "  barely used. "],
        "Title": "Road Bike",
    }
    return {
        "uuid": "C_test",
        "scenario": {
            "category": "bike",
            "kbs": [
                {"personal": {"Bottomline": None, "Role": "buyer", "Target": 60}, "item": item},
                {"personal": {"Bottomline": None, "Role": "seller", "Target": 100}, "item": item},
            ],
        },
        "outcome": {"reward": reward, "offer": {"price": deal, "sides": ""} if deal else None},
        "events": events,
    }


@pytest.fixture
def accepted() -> dict:
    return make_dialogue(
        [
            msg(BUYER, "Hi, is the bike in good shape?", "inquiry"),
            msg(SELLER, "Yes,   it is barely used.\\"),
            msg(SELLER, "i just tuned it up."),
            msg(BUYER, "??"),
            msg(BUYER, "Would you take $70?", "init-price", 70),
            msg(SELLER, "That is low. I can do $90.", "counter-price", 90),
            msg(BUYER, "Meet me at $85?", "counter-price", 85),
            msg(SELLER, "Okay, $85 works.", "agree", 85),
            msg(BUYER, "Great, see you tomorrow."),
            marker(BUYER, "offer", 85),
            marker(SELLER, "accept"),
        ]
    )


def test_accepted_dialogue_conversion(accepted):
    record = pc.convert_dialogue(accepted)
    messages = record["messages"]
    roles = [m["role"] for m in messages]

    assert roles == ["system"] + ["user", "assistant"] * 4
    system = messages[0]["content"]
    assert "Road Bike" in system and "$100" in system and "Blue road bike, barely used." in system
    assert "$60" not in system  # the buyer's private target never leaks into the prompt
    # Consecutive seller turns merged, whitespace and trailing backslash cleaned, "i" fixed.
    assert messages[2]["content"] == "Yes, it is barely used. I just tuned it up."
    # "??" noise dropped, so the buyer's two turns do not merge it in.
    assert messages[3]["content"] == "Would you take $70?"
    # The deal ended on the buyer's turn: the seller confirms the agreed price.
    assert messages[-2]["content"] == "Great, see you tomorrow."
    assert "$85" in messages[-1]["content"]
    assert not any(m["content"] in ("", "offer", "accept") for m in messages)
    assert record["tools"] == []
    assert record["meta"] == {
        "source": "craigslist",
        "category": "bike",
        "listing_price": 100,
        "outcome": "accept",
        "agreed_price": 85.0,
        "original_id": "C_test",
    }


def test_conversion_is_deterministic(accepted):
    assert pc.convert_dialogue(accepted) == pc.convert_dialogue(copy.deepcopy(accepted))


def test_seller_first_gets_buyer_opener_and_bare_greeting_is_dropped():
    events = [
        msg(SELLER, "Hello there!"),
        msg(BUYER, "Hi, how much for the bike?"),
        msg(SELLER, "I am asking $100, it is a great bike.", "init-price", 100),
        msg(BUYER, "Would you take $90?", "counter-price", 90),
        msg(SELLER, "Sorry, I can't go that low.", "disagree"),
        marker(BUYER, "offer", 90),
        marker(SELLER, "reject"),
    ]
    record = pc.convert_dialogue(make_dialogue(events, reward=0, deal=None))
    assert record["messages"][1] == {"role": "user", "content": "Hi, how much for the bike?"}

    events[0] = msg(SELLER, "Hi, want to hear more about my bike?")
    record = pc.convert_dialogue(make_dialogue(events, reward=0, deal=None))
    assert record["messages"][1]["content"] in pc.OPENERS
    assert record["messages"][2]["role"] == "assistant"
    assert record["meta"]["outcome"] == "reject"
    assert record["meta"]["agreed_price"] is None


def test_rejected_dialogue_drops_trailing_buyer_turn():
    events = [
        msg(BUYER, "Is this available?"),
        msg(SELLER, "Yes, it is."),
        msg(BUYER, "Would you take $50?", "init-price", 50),
        msg(SELLER, "No, that is far too low. $95 is my best.", "counter-price", 95),
        msg(BUYER, "Then no thanks."),
        marker(SELLER, "offer", 95),
        marker(BUYER, "reject"),
    ]
    record = pc.convert_dialogue(make_dialogue(events, reward=0, deal=None))
    assert record["messages"][-1] == {
        "role": "assistant",
        "content": "No, that is far too low. $95 is my best.",
    }


def test_unusable_dialogues_are_skipped(accepted):
    short = make_dialogue(
        [msg(BUYER, "Would you take $80?", "init-price", 80), msg(SELLER, "Sure.", "agree")]
    )
    assert pc.convert_dialogue(short) is None

    lowball = make_dialogue(accepted["events"], deal=40.0)
    assert pc.skip_reason(lowball) == "deal_price_out_of_range"
    assert pc.convert_dialogue(lowball) is None

    housing = copy.deepcopy(accepted)
    housing["scenario"]["kbs"][1]["item"]["Category"] = "housing"
    assert pc.skip_reason(housing) == "excluded_category"

    ui = copy.deepcopy(accepted)
    ui["events"][0] = msg(BUYER, "Please submit the offer.")
    assert pc.skip_reason(ui) == "ui_reference"

    no_price = make_dialogue([msg(BUYER, "Hi"), msg(SELLER, "Hello")] * 3)
    assert pc.skip_reason(no_price) == "no_price_talk"


def test_select_records_mixes_outcomes(accepted):
    rejected = make_dialogue(
        [
            msg(BUYER, "Would you take $50?", "init-price", 50),
            msg(SELLER, "No, $95 is my best.", "counter-price", 95),
            msg(BUYER, "How about $60?", "counter-price", 60),
            msg(SELLER, "Sorry, I will pass.", "disagree"),
            marker(BUYER, "offer", 60),
            marker(SELLER, "reject"),
        ],
        reward=0,
        deal=None,
    )
    dialogues = []
    for i in range(8):
        for source in (accepted, rejected):
            d = copy.deepcopy(source)
            d["uuid"] = f"C_{i}_{source['outcome']['reward']}"
            dialogues.append(d)

    records, skipped = pc.select_records(dialogues, n=5, seed=0, non_deal_frac=0.2)
    outcomes = [r["meta"]["outcome"] for r in records]
    assert sorted(outcomes) == ["accept"] * 4 + ["reject"]
    assert not skipped
    assert records == pc.select_records(dialogues, n=5, seed=0, non_deal_frac=0.2)[0]


@pytest.mark.parametrize(
    ("value", "expected"), [(7, "$7"), (7.0, "$7"), (7.5, "$7.50"), (1250, "$1,250")]
)
def test_format_price(value, expected):
    assert pc.format_price(value) == expected
