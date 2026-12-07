"""Synthetic data by self-play: the teacher model (TEACHER_* env) drives the real agent graph
and tools while the simulated customer (CUSTOMER_* env) plays a persona.

    uv run python scripts/generate_data.py --n 600 --concurrency 4

Every episode is appended to data/generated/selfplay_raw.jsonl (resumable: finished scenario
IDs are skipped). Episodes are kept for training only if they succeeded with no rule
violations, no bad tool calls and no malformed outputs; scripts/build_dataset.py does the
filtering and splitting.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from sauda.agent import Agent
from sauda.config import DATA_DIR, get_settings
from sauda.data_format import read_jsonl
from sauda.eval.metrics import episode_metrics, is_clean_for_training
from sauda.llm import make_chat_model
from sauda.sim.runner import Episode, run_episode
from sauda.sim.scenarios import make_scenario

RAW_PATH = DATA_DIR / "generated" / "selfplay_raw.jsonl"
GEN_SEED = 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=600)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=GEN_SEED)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    done = {r["scenario"]["id"] for r in read_jsonl(RAW_PATH)} if RAW_PATH.exists() else set()
    scenarios = [make_scenario(i, seed=args.seed) for i in range(args.start, args.start + args.n)]
    todo = [s for s in scenarios if s.id not in done]
    teacher = get_settings().llm("teacher")
    print(f"Teacher {teacher.model}; {len(done)} done, {len(todo)} to generate")

    def work(scenario):
        index = int(scenario.id.rsplit("-", 1)[1])  # spreads episodes over the model pools
        teacher_llm = make_chat_model("teacher", temperature=0.5, pick=index)
        agent = Agent(llm=teacher_llm)
        customer = make_chat_model("customer", temperature=0.9, pick=index)
        episode = run_episode(agent, customer, scenario)
        episode.agent_model = teacher_llm.model
        return episode

    kept = 0
    with (
        ThreadPoolExecutor(max_workers=args.concurrency) as pool,
        RAW_PATH.open("a", encoding="utf-8") as f,
    ):
        futures = [pool.submit(work, s) for s in todo]
        for n, fut in enumerate(as_completed(futures), start=1):
            episode: Episode = fut.result()
            m = episode_metrics(episode)
            record = episode.model_dump(mode="json") | {"metrics": m.model_dump()}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            good = is_clean_for_training(m)
            kept += good
            print(
                f"  {n}/{len(todo)} {m.scenario_id} {m.persona:15s} keep={good} "
                f"success={m.task_success} end={m.end_reason} turns={m.customer_turns} "
                f"({episode.seconds}s)" + (f" ERROR {episode.error[:120]}" if episode.error else "")
            )
    print(f"Done. Kept {kept}/{len(todo)} new episodes.")


if __name__ == "__main__":
    main()
