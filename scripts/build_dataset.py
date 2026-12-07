"""Filter self-play episodes, mix in CraigslistBargains, and write train/val/test splits.

    uv run python scripts/build_dataset.py

Self-play episodes are split 80/10/10 by scenario. CraigslistBargains dialogues
(data/processed/craigslist.jsonl, from scripts/prepare_craigslist.py) go to train only, so
validation and test measure our task alone. Also writes data/processed/stats.json.
"""

import argparse
import json
import random
from collections import Counter

from sauda.config import DATA_DIR
from sauda.data_format import read_jsonl, to_training_record, write_jsonl
from sauda.eval.metrics import EpisodeMetrics, is_clean_for_training

RAW_PATH = DATA_DIR / "generated" / "selfplay_raw.jsonl"
CRAIGSLIST_PATH = DATA_DIR / "processed" / "craigslist.jsonl"
OUT_DIR = DATA_DIR / "processed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    # Keep Craigslist (no tools) from outnumbering the tool-calling self-play data.
    parser.add_argument("--max-craigslist", type=int, default=40)
    parser.add_argument("--eval-frac", type=float, default=0.12, help="share for val and test each")
    args = parser.parse_args()

    raw = read_jsonl(RAW_PATH)
    clean = [r for r in raw if is_clean_for_training(EpisodeMetrics(**r["metrics"]))]
    print(f"Self-play: {len(clean)}/{len(raw)} episodes pass the quality filter")

    records = [
        to_training_record(
            r["messages"],
            meta={
                "source": "selfplay",
                "scenario_id": r["scenario"]["id"],
                "persona": r["scenario"]["persona"],
                "deal_feasible": r["scenario"]["deal_feasible"],
                "customer_turns": r["customer_turns"],
            },
        )
        for r in clean
    ]
    rng = random.Random(args.seed)
    rng.shuffle(records)
    n = len(records)
    n_test, n_val = round(args.eval_frac * n), round(args.eval_frac * n)
    test, val, train = records[:n_test], records[n_test : n_test + n_val], records[n_test + n_val :]

    craigslist = read_jsonl(CRAIGSLIST_PATH) if CRAIGSLIST_PATH.exists() else []
    craigslist = craigslist[: args.max_craigslist]
    train = train + craigslist
    rng.shuffle(train)

    for name, split in (("train", train), ("val", val), ("test", test)):
        write_jsonl(OUT_DIR / f"{name}.jsonl", split)

    stats = {
        "selfplay_raw": len(raw),
        "selfplay_kept": n,
        "craigslist_in_train": len(craigslist),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "personas_kept": dict(Counter(r["meta"]["persona"] for r in records)),
        "rejected_reasons": dict(
            Counter(_reject_reason(EpisodeMetrics(**r["metrics"])) for r in raw)
            - Counter({"kept": n})
        ),
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


def _reject_reason(m: EpisodeMetrics) -> str:
    if is_clean_for_training(m):
        return "kept"
    if m.end_reason in ("error", "max_turns"):
        return m.end_reason
    if m.violations:
        return "violation"
    if m.bad_tool_calls or m.malformed_outputs:
        return "bad_tool_calls"
    return "task_failed"


if __name__ == "__main__":
    main()
