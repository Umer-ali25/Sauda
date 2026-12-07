"""Convert a subset of CraigslistBargains (He et al., 2018) into negotiation-only chat records.

Our agent is the seller, so seller turns become `assistant` messages and buyer turns become
`user` messages. Each record gets a seller system prompt for its listing and `tools: []`.

Source: the authors' original CoCoA release on CodaLab (the Hugging Face copy only ships a
legacy loading script, which the datasets-server no longer runs). The raw JSON is cached in
data/raw/craigslist/ so reruns work offline.

Run: uv run python scripts/prepare_craigslist.py [--n 150] [--seed 42]
"""

import argparse
import json
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path

from sauda.data_format import write_jsonl

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "craigslist"
OUT = ROOT / "data" / "processed" / "craigslist.jsonl"

# Train split of the original release (5,247 dialogues).
TRAIN_URL = (
    "https://worksheets.codalab.org/rest/bundles/0xd34bbbc5fb3b4fccbd19e10756ca8dd7"
    "/contents/blob/parsed.json"
)

MIN_TURNS = 4  # real user + assistant messages after cleaning and merging
MIN_SELLER_TURNS = 2
MIN_DEAL_RATIO = 0.7  # accepted deals below 70% of the listing price teach the seller to cave
MAX_DEAL_RATIO = 1.0
EXCLUDED_CATEGORIES = {"housing"}  # rental listings, not a one-off item sale
NON_DEAL_OUTCOMES = {"reject"}  # explicit offer + reject; cleaner than abandoned chats
MAX_DESCRIPTION_CHARS = 300

SELLER_SYSTEM_PROMPT = """\
You are a seller on an online classifieds site, chatting with a buyer about one item you \
listed. Your goal is to sell it at a good price.

{listing}

Negotiation: the listing price is your target. If the buyer asks for a discount, concede in \
small steps and give a reason for your price. You have a private lowest price in mind: never \
reveal it, and never agree to a price you are not happy with. It is fine to say no politely.

Style: friendly, short (1 to 3 sentences), one question at a time. Reply in English.\
"""

OPENERS = [
    "Hi, is this still available?",
    "Hi! Is this still for sale?",
    "Hello, is the item still available?",
]

CONFIRMATIONS = [
    "Deal! {price} it is. Thanks!",
    "Okay, {price} works for me. It's a deal.",
    "Sounds good, we have a deal at {price}.",
    "Great, {price} it is. Thank you!",
]


# --- download -------------------------------------------------------------------------------


def load_raw(refresh: bool = False) -> list[dict]:
    path = RAW_DIR / "train.json"
    if refresh or not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {TRAIN_URL}")
        request = urllib.request.Request(TRAIN_URL, headers={"User-Agent": "sauda-data-prep"})
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as f:
            f.write(response.read())
        tmp.replace(path)
    with path.open(encoding="utf-8") as f:
        return json.load(f)


# --- conversion (pure) ----------------------------------------------------------------------


def format_price(value: float) -> str:
    return f"${value:,.0f}" if float(value).is_integer() else f"${value:,.2f}"


# Crowdworkers sometimes talk about the task interface ("submit", "hit accept"); skip those.
UI_REFERENCE = re.compile(
    r"\b(click|submit\w*|button|turk|bonus|the task|hit (accept|submit|the)"
    r"|(send|enter|input) (me )?the offer|accept the offer)\b",
    re.IGNORECASE,
)
GREETING = re.compile(r"^(hi|hello|hey|hiya|howdy)( there)?[\s!.,]*$", re.IGNORECASE)


def clean_text(text: str | None) -> str:
    text = (text or "").strip().rstrip("\\")
    text = text.replace("\\", "/")
    return re.sub(r"\s+", " ", text).strip()


def tidy_turn(text: str) -> str:
    """Light casing fixes for chat text: standalone "i" and a lowercase first word."""
    text = re.sub(r"\bi\b", "I", text)
    first = text.split(" ", 1)[0]
    if first.islower():
        text = text[0].upper() + text[1:]
    return text


def is_noise(text: str) -> bool:
    """Empty, a single character, or no letters/digits at all ("??", "...")."""
    return len(text) < 2 or not re.search(r"[A-Za-z0-9]", text)


def truncate(text: str, limit: int = MAX_DESCRIPTION_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,.;:-") + "..."


def get_outcome(dialogue: dict) -> tuple[str, float | None]:
    """Return (outcome, agreed price). Outcome: accept, reject, quit or no_deal."""
    outcome = dialogue.get("outcome") or {}
    offer = outcome.get("offer") or {}
    actions = {e["action"] for e in dialogue["events"]}
    if outcome.get("reward") == 1 and offer.get("price") is not None:
        return "accept", float(offer["price"])
    if "reject" in actions:
        return "reject", None
    if "quit" in actions:
        return "quit", None
    return "no_deal", None


def seller_kb(dialogue: dict) -> tuple[int, dict]:
    """Return (seller agent index, seller knowledge base)."""
    for index, kb in enumerate(dialogue["scenario"]["kbs"]):
        if kb["personal"]["Role"] == "seller":
            return index, kb
    raise ValueError("no seller in dialogue")


def skip_reason(dialogue: dict) -> str | None:
    """Why a dialogue is unusable before conversion, or None if it is eligible."""
    try:
        _, kb = seller_kb(dialogue)
    except (KeyError, ValueError):
        return "no_seller"
    item = kb["item"]
    if item.get("Category") in EXCLUDED_CATEGORIES:
        return "excluded_category"
    if not item.get("Price") or item["Price"] <= 0:
        return "no_listing_price"
    messages = [e for e in dialogue["events"] if e["action"] == "message"]
    if any(not (e["data"] or "").isascii() for e in messages):
        return "non_ascii"
    if any(UI_REFERENCE.search(e["data"] or "") for e in messages):
        return "ui_reference"
    if not any((e.get("metadata") or {}).get("price") is not None for e in messages):
        return "no_price_talk"
    outcome, agreed = get_outcome(dialogue)
    if outcome == "accept" and not MIN_DEAL_RATIO <= agreed / item["Price"] <= MAX_DEAL_RATIO:
        return "deal_price_out_of_range"
    return None


def build_system_prompt(item: dict) -> str:
    lines = [f"Item: {clean_text(item.get('Title')) or 'Listed item'}"]
    if item.get("Category"):
        lines.append(f"Category: {item['Category']}")
    description = clean_text(" ".join(item.get("Description") or []))
    if description:
        lines.append(f"Description: {truncate(description)}")
    lines.append(f"Listing price: {format_price(item['Price'])}")
    return SELLER_SYSTEM_PROMPT.format(listing="\n".join(lines))


def convert_dialogue(dialogue: dict) -> dict | None:
    """One source dialogue -> one training record, or None if it is unusable.

    Deterministic: the opener and confirmation phrasing are picked with an RNG seeded by the
    dialogue's uuid.
    """
    if skip_reason(dialogue) is not None:
        return None
    seller_index, kb = seller_kb(dialogue)
    item = kb["item"]
    outcome, agreed = get_outcome(dialogue)
    rng = random.Random(dialogue["uuid"])

    # Messages only: offer/accept/reject/quit marker events are dropped. Merge same-role runs.
    turns: list[dict] = []
    for event in dialogue["events"]:
        if event["action"] != "message":
            continue
        text = clean_text(event["data"])
        if is_noise(text):
            continue
        role = "assistant" if event["agent"] == seller_index else "user"
        text = tidy_turn(text)
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += " " + text
        else:
            turns.append({"role": role, "content": text})

    # A bare seller "hi" before the buyer's first message adds nothing; let the buyer open.
    if len(turns) > 1 and turns[0]["role"] == "assistant" and GREETING.match(turns[0]["content"]):
        turns.pop(0)
    # A trailing buyer turn is kept only for accepted deals: the seller confirms it below.
    if turns and turns[-1]["role"] == "user" and outcome != "accept":
        turns.pop()
    seller_turns = sum(t["role"] == "assistant" for t in turns)
    if len(turns) < MIN_TURNS or seller_turns < MIN_SELLER_TURNS:
        return None

    if turns[0]["role"] == "assistant":
        turns.insert(0, {"role": "user", "content": rng.choice(OPENERS)})
    if turns[-1]["role"] == "user":  # accepted deal that ended on the buyer's agreement
        confirmation = rng.choice(CONFIRMATIONS).format(price=format_price(agreed))
        turns.append({"role": "assistant", "content": confirmation})

    messages = [{"role": "system", "content": build_system_prompt(item)}, *turns]
    meta = {
        "source": "craigslist",
        "category": item.get("Category"),
        "listing_price": item["Price"],
        "outcome": outcome,
        "agreed_price": agreed,
        "original_id": dialogue["uuid"],
    }
    return {"messages": messages, "tools": [], "meta": meta}


def select_records(
    dialogues: list[dict], n: int, seed: int, non_deal_frac: float
) -> tuple[list[dict], Counter]:
    """Convert all dialogues, then sample ~(1 - non_deal_frac) accepted deals and the rest
    explicit rejections. Returns (records, skip-reason counts)."""
    skipped: Counter = Counter()
    deals, non_deals = [], []
    for dialogue in dialogues:
        reason = skip_reason(dialogue)
        record = convert_dialogue(dialogue) if reason is None else None
        if record is None:
            skipped[reason or "too_short"] += 1
            continue
        outcome = record["meta"]["outcome"]
        if outcome == "accept":
            deals.append(record)
        elif outcome in NON_DEAL_OUTCOMES:
            non_deals.append(record)
        else:
            skipped[f"outcome_{outcome}"] += 1

    rng = random.Random(seed)
    n_non_deal = min(round(n * non_deal_frac), len(non_deals))
    n_deal = min(n - n_non_deal, len(deals))
    records = rng.sample(deals, n_deal) + rng.sample(non_deals, n_non_deal)
    rng.shuffle(records)
    return records, skipped


# --- main -----------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=150, help="number of records to write")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--non-deal-frac", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--refresh", action="store_true", help="re-download the raw data")
    args = parser.parse_args()

    dialogues = load_raw(refresh=args.refresh)
    records, skipped = select_records(dialogues, args.n, args.seed, args.non_deal_frac)
    write_jsonl(args.out, records)

    turns = [len(r["messages"]) - 1 for r in records]
    outcomes = Counter(r["meta"]["outcome"] for r in records)
    categories = Counter(r["meta"]["category"] for r in records)
    print(f"Source dialogues: {len(dialogues)}; skipped: {dict(skipped.most_common())}")
    print(f"Wrote {len(records)} records to {args.out}")
    if records:
        print(f"Avg turns (user + assistant): {sum(turns) / len(turns):.1f}")
        print(f"Outcomes: {dict(outcomes.most_common())}")
        print(f"Categories: {dict(categories.most_common())}")
        print("\nExample:")
        print(json.dumps(records[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
