"""Online evaluation: the agent (AGENT_* env) against simulated customers (CUSTOMER_* env).

    uv run python scripts/run_eval.py --label baseline --n 50 --concurrency 4
    uv run python scripts/run_eval.py --label gemini --agent-role teacher --n 10

Scenarios come from a fixed seed (default 1000, disjoint from data generation seeds), so
every model faces exactly the same customers. Writes <out>/conversations.jsonl and
<out>/metrics.json. Reruns resume: finished scenario IDs are skipped.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from sauda.agent import Agent
from sauda.config import REPORTS_DIR, get_settings
from sauda.data_format import read_jsonl
from sauda.eval.judge import judge_transcript
from sauda.eval.metrics import EpisodeMetrics, aggregate, episode_metrics
from sauda.llm import make_chat_model
from sauda.sim.runner import Episode, run_episode
from sauda.sim.scenarios import make_scenario

EVAL_SEED = 1000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--agent-role", default="agent", choices=["agent", "teacher"])
    parser.add_argument("--judge", action="store_true", help="also score with the LLM judge")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    out = args.out or REPORTS_DIR / "runs" / args.label
    out.mkdir(parents=True, exist_ok=True)
    convo_path = out / "conversations.jsonl"
    done = {r["scenario"]["id"]: r for r in read_jsonl(convo_path)} if convo_path.exists() else {}

    cfg = get_settings().llm(args.agent_role)
    print(f"[{args.label}] agent model {cfg.model} @ {cfg.base_url}; {len(done)} already done")
    scenarios = [make_scenario(i, seed=args.seed) for i in range(args.n)]
    todo = [s for s in scenarios if s.id not in done]

    def work(scenario):
        index = int(scenario.id.rsplit("-", 1)[1])
        agent_llm = make_chat_model(args.agent_role, temperature=0.2, pick=index)
        customer = make_chat_model("customer", temperature=0.9, pick=index)
        episode = run_episode(Agent(llm=agent_llm), customer, scenario)
        episode.agent_model = agent_llm.model
        record = episode.model_dump(mode="json")
        if args.judge and episode.end_reason != "error":
            record["judge"] = judge_transcript(
                make_chat_model("judge", temperature=0.0, pick=index), episode.messages
            )
        return record

    with (
        ThreadPoolExecutor(max_workers=args.concurrency) as pool,
        convo_path.open("a", encoding="utf-8") as f,
    ):
        futures = [pool.submit(work, s) for s in todo]
        for n, fut in enumerate(as_completed(futures), start=1):
            record = fut.result()
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            done[record["scenario"]["id"]] = record
            m = episode_metrics(Episode.model_validate(record))
            print(
                f"  {n}/{len(todo)} {m.scenario_id} {m.persona:15s} success={m.task_success} "
                f"placed={m.placed} end={m.end_reason} turns={m.customer_turns}"
            )

    records = [done[s.id] for s in scenarios if s.id in done]
    per_episode: list[EpisodeMetrics] = [
        episode_metrics(Episode.model_validate(r)) for r in records
    ]
    summary = {"label": args.label, "agent_model": cfg.model, **aggregate(per_episode)}
    judged = [r["judge"] for r in records if r.get("judge")]
    if judged:
        summary["judge"] = {
            k: round(sum(j[k] for j in judged if k in j) / len(judged), 3)
            for k in ("naturalness", "helpfulness", "fairness")
        }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "episode_metrics.jsonl").write_text(
        "\n".join(m.model_dump_json() for m in per_episode) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
