"""Filter self-play episodes, mix in CraigslistBargains, and write train/val/test splits.

    uv run python scripts/build_dataset.py

Self-play episodes are split 80/10/10 by scenario. CraigslistBargains dialogues
(data/processed/craigslist.jsonl, from scripts/prepare_craigslist.py) go to train only, so
validation and test measure our task alone. Also writes data/processed/stats.json.

Version 3 dataset (opt-in; the defaults above are unchanged):

    uv run python scripts/build_dataset.py --out data/processed_v3 --max-craigslist 10 \
        --reply-filter --hold-out data/backup_v1/processed

`--reply-filter` re-checks every assistant reply of each kept episode with the reply check
(src/sauda/agent/reply_check.py) and drops episodes whose replies reveal the floor or target
price or quote a price below the floor. Episodes generated before the reply check existed can
contain such replies, and the model should not learn them.

`--hold-out DIR` keeps every scenario from DIR/test.jsonl in the new test split and every
scenario from DIR/val.jsonl in the new validation split, so a model trained on the new data
never sees the conversations an earlier model was evaluated on.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from sauda.config import DATA_DIR
from sauda.data_format import read_jsonl, to_training_record, write_jsonl
from sauda.eval.metrics import EpisodeMetrics, is_clean_for_training
from sauda.tools import Session, ToolEvent

RAW_PATH = DATA_DIR / "generated" / "selfplay_raw.jsonl"
CRAIGSLIST_PATH = DATA_DIR / "processed" / "craigslist.jsonl"
OUT_DIR = DATA_DIR / "processed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    # Keep Craigslist (no tools) from outnumbering the tool-calling self-play data.
    parser.add_argument("--max-craigslist", type=int, default=40)
    parser.add_argument("--eval-frac", type=float, default=0.12, help="share for val and test each")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output folder for the splits")
    parser.add_argument(
        "--reply-filter",
        action="store_true",
        help="drop episodes whose replies fail the reply check (revealed limits, below floor)",
    )
    parser.add_argument(
        "--hold-out",
        type=Path,
        help="folder with an earlier test.jsonl/val.jsonl whose scenarios must stay out of train",
    )
    args = parser.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = read_jsonl(RAW_PATH)
    if args.reply_filter:
        # Reply violations recorded while the episode was generated may come from an older
        # version of the reply check, so judge cleanliness without them and re-check below.
        clean = [r for r in raw if _clean_without_reply_violations(r)]
    else:
        clean = [r for r in raw if is_clean_for_training(EpisodeMetrics(**r["metrics"]))]
    print(f"Self-play: {len(clean)}/{len(raw)} episodes pass the quality filter")
    reply_rejected = 0
    if args.reply_filter:
        passed = [r for r in clean if not reply_issues(r) and not _has_fallback_reply(r)]
        reply_rejected = len(clean) - len(passed)
        clean = passed
        print(f"Reply filter: dropped {reply_rejected}, kept {len(clean)}")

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
    if args.hold_out:
        old_test = _scenario_ids(args.hold_out / "test.jsonl")
        old_val = _scenario_ids(args.hold_out / "val.jsonl")
        sid = lambda r: r["meta"]["scenario_id"]  # noqa: E731
        test = [r for r in records if sid(r) in old_test]
        val = [r for r in records if sid(r) in old_val]
        rest = [r for r in records if sid(r) not in old_test | old_val]
        n_more_test = max(0, n_test - len(test))
        n_more_val = max(0, n_val - len(val))
        test += rest[:n_more_test]
        val += rest[n_more_test : n_more_test + n_more_val]
        train = rest[n_more_test + n_more_val :]
        print(f"Hold-out: {len(old_test)} earlier test and {len(old_val)} earlier val scenarios kept out of train")
    else:
        test, val = records[:n_test], records[n_test : n_test + n_val]
        train = records[n_test + n_val :]

    craigslist = read_jsonl(CRAIGSLIST_PATH) if CRAIGSLIST_PATH.exists() else []
    craigslist = craigslist[: args.max_craigslist]
    train = train + craigslist
    rng.shuffle(train)

    for name, split in (("train", train), ("val", val), ("test", test)):
        write_jsonl(out_dir / f"{name}.jsonl", split)

    stats = {
        "selfplay_raw": len(raw),
        "selfplay_kept": n,
        "craigslist_in_train": len(craigslist),
        "reply_filter": args.reply_filter,
        "reply_filter_dropped": reply_rejected,
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "personas_kept": dict(Counter(r["meta"]["persona"] for r in records)),
        "rejected_reasons": dict(
            Counter(_reject_reason(EpisodeMetrics(**r["metrics"])) for r in raw)
            - Counter({"kept": n})
        ),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


def _scenario_ids(path: Path) -> set[str]:
    return {r["meta"]["scenario_id"] for r in read_jsonl(path) if r["meta"].get("scenario_id")}


def _clean_without_reply_violations(record: dict) -> bool:
    from sauda.eval.metrics import episode_metrics
    from sauda.sim.runner import Episode

    episode = Episode.model_validate(record)
    episode.session.violations = [
        v for v in episode.session.violations if not v.kind.startswith("reply_")
    ]
    return is_clean_for_training(episode_metrics(episode))


def _has_fallback_reply(record: dict) -> bool:
    """True if the agent fell back to a canned reply; such turns should not be learned."""
    from sauda.agent.graph import FALLBACK_REPLY
    from sauda.agent.reply_check import FALLBACKS

    canned = {FALLBACK_REPLY, *FALLBACKS.values()}
    return any(
        m.get("role") == "assistant" and m.get("content") in canned for m in record["messages"]
    )


def reply_issues(record: dict) -> list[str]:
    """Reply-check problems in an episode's assistant replies (price and limit checks only).

    Only the final session is stored, so per-turn claims ("I have placed your order") cannot be
    judged after the fact. The probe session therefore marks the order as placed and the order
    as updated in the current turn, which switches those two claim checks off; the price and
    limit checks use the products seen anywhere in the episode.
    """
    from sauda.agent.reply_check import check_reply
    from sauda.catalog import get_catalog

    probe = Session.model_validate(record["session"])
    probe.placed_order_id = probe.placed_order_id or "offline-check"
    probe.events.append(
        ToolEvent(turn=probe.user_turns, name="update_order", args={}, ok=True, result={})
    )
    issues = []
    for m in record["messages"]:
        if m.get("role") == "assistant" and isinstance(m.get("content"), str):
            issue = check_reply(m["content"], probe, get_catalog())
            if issue:
                issues.append(issue)
    return issues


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
