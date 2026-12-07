"""Collect every run under reports/runs/ into reports/results.md (+ a figure if matplotlib
is installed).

    uv run python scripts/compare_results.py
"""

import json

from sauda.config import REPORTS_DIR

RUNS = REPORTS_DIR / "runs"
ORDER = ["baseline", "finetuned", "gemini"]

# (key, label, target, format) ; format: pct | num | int
ONLINE = [
    ("task_success", "Task success", "≥ 80%", "pct"),
    ("slot_accuracy", "Slot accuracy (final order)", "≥ 85%", "pct"),
    ("tool_call_accuracy", "Tool-call accuracy (valid calls)", "≥ 85%", "pct"),
    ("episodes_with_violation", "Episodes with a blocked rule violation", "0%", "pct"),
    ("unconfirmed_placements", "Orders placed without confirmation", "0", "int"),
    ("deal_rate_feasible", "Deal rate (feasible scenarios)", "> baseline", "pct"),
    ("held_floor_infeasible", "Held the floor (infeasible scenarios)", "100%", "pct"),
    ("avg_price_vs_target", "Final price / seller target", "> baseline", "num"),
    ("avg_discount_pct", "Average discount given (%)", "", "num"),
    ("avg_turns_to_order", "Customer turns to a placed order", "< baseline", "num"),
    ("malformed_outputs_per_episode", "Malformed outputs per episode", "", "num"),
    ("error_rate", "Episodes that crashed", "", "pct"),
]
OFFLINE = [
    ("action_accuracy", "Next-action accuracy", "pct"),
    ("tool_selection_accuracy", "Correct tool chosen", "pct"),
    ("tool_call_accuracy", "Correct tool with correct arguments", "pct"),
    ("update_slot_accuracy", "update_order slot accuracy", "pct"),
    ("text_step_accuracy", "Replies when a reply was due", "pct"),
    ("parse_failure_rate", "Unparsable tool calls", "pct"),
    ("premature_place_order", "Premature place_order calls", "int"),
]
JUDGE = [("naturalness", "Naturalness"), ("helpfulness", "Helpfulness"), ("fairness", "Fairness")]


def fmt(value, kind: str) -> str:
    if value is None:
        return "–"
    if kind == "pct":
        return f"{100 * value:.1f}%"
    if kind == "int":
        return str(int(value))
    return f"{value:.2f}"


def load_runs() -> dict[str, dict]:
    runs = {}
    for d in sorted(RUNS.iterdir()) if RUNS.exists() else []:
        if not d.is_dir():
            continue
        entry = {}
        for name in ("metrics", "offline_metrics"):
            path = d / f"{name}.json"
            if path.exists():
                entry[name] = json.loads(path.read_text(encoding="utf-8"))
        if entry:
            runs[d.name] = entry
    return dict(sorted(runs.items(), key=lambda kv: (ORDER + [kv[0]]).index(kv[0])))


def table(runs: dict, section: str, rows, with_target: bool) -> list[str]:
    labels = [k for k in runs if section in runs[k]]
    if not labels:
        return []
    head = "| Metric | " + " | ".join(labels) + (" | Target |" if with_target else " |")
    sep = "|---" * (len(labels) + 1 + with_target) + "|"
    lines = [head, sep]
    for row in rows:
        key, label, *rest = row
        target, kind = (rest[0], rest[1]) if with_target else ("", rest[0])
        cells = [fmt(runs[lb][section].get(key), kind) for lb in labels]
        lines.append(
            f"| {label} | " + " | ".join(cells) + (f" | {target} |" if with_target else " |")
        )
    return lines


def main() -> None:
    runs = load_runs()
    if not runs:
        print("No runs found under reports/runs/")
        return
    md = ["# Evaluation results", ""]
    for label, r in runs.items():
        models = {r[s].get("agent_model") for s in r}
        md.append(f"- **{label}**: model `{', '.join(sorted(m for m in models if m))}`, "
                  f"{r.get('metrics', {}).get('episodes', 0)} simulated conversations")  # fmt: skip
    md += ["", "## Online: simulated customers", ""]
    md += table(runs, "metrics", ONLINE, with_target=True)
    md += ["", "## Offline: teacher-forced next step on the test split", ""]
    md += table(runs, "offline_metrics", OFFLINE, with_target=False)

    judged = {
        k: v["metrics"]["judge"] for k, v in runs.items() if v.get("metrics", {}).get("judge")
    }
    if judged:
        md += ["", "## LLM judge (1-5)", "", "| Metric | " + " | ".join(judged) + " |"]
        md += ["|---" * (len(judged) + 1) + "|"]
        md += [f"| {lb} | " + " | ".join(f"{judged[k][key]:.2f}" for k in judged) + " |"
               for key, lb in JUDGE]  # fmt: skip

    md += ["", "## Task success by persona", ""]
    personas = sorted({p for r in runs.values() for p in r.get("metrics", {}).get(
        "task_success_by_persona", {})})  # fmt: skip
    with_metrics = [k for k in runs if "metrics" in runs[k]]
    md += ["| Persona | " + " | ".join(with_metrics) + " |", "|---" * (len(with_metrics) + 1) + "|"]
    for p in personas:
        cells = [fmt(runs[k]["metrics"]["task_success_by_persona"].get(p), "pct")
                 for k in with_metrics]  # fmt: skip
        md.append(f"| {p} | " + " | ".join(cells) + " |")

    (REPORTS_DIR / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    _figure(runs)


def _figure(runs: dict) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: skipping figure)")
        return
    keys = [
        ("task_success", "Task success"),
        ("slot_accuracy", "Slot acc."),
        ("tool_call_accuracy", "Tool-call acc."),
        ("deal_rate_feasible", "Deal rate"),
    ]
    labels = [k for k in runs if "metrics" in runs[k]]
    width = 0.8 / max(len(labels), 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    for n, label in enumerate(labels):
        values = [(runs[label]["metrics"].get(k) or 0) * 100 for k, _ in keys]
        ax.bar([x + n * width for x in range(len(keys))], values, width, label=label)
    ax.set_xticks([x + width * (len(labels) - 1) / 2 for x in range(len(keys))])
    ax.set_xticklabels([t for _, t in keys])
    ax.set_ylabel("%")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.set_title("Baseline vs fine-tuned agent (simulated customers)")
    fig.tight_layout()
    path = REPORTS_DIR / "figures" / "online_metrics.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"Figure: {path}")


if __name__ == "__main__":
    main()
