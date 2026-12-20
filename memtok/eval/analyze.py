"""T-A6 failure analysis over finished runs.

    python -m memtok.eval.analyze --runs main-s0 ctrl-identity64-s0 b1 --names E-main C-full B1 \
        --split val_eval_1k --out docs/figures

Writes per-task / per-category / goal-count / order-keyword tables (markdown + csv), error-type
counts, five worked failure cases, and a per-task bar chart.
"""
import argparse
import csv
import json
import re
from collections import defaultdict

from memtok import paths
from memtok.eval.metrics import parse_list_string, score_rows

ORDER_WORDS = ["first", "last", "before", "after", "then", "order", "earliest", "latest", "previous", "next",
               "second", "third", "finally", "most recent", "earlier", "later"]
_ORDER = re.compile(r"\b(" + "|".join(re.escape(w) for w in ORDER_WORDS) + r")\b", re.I)


def error_type(gt_s, pr_s):
    gt, pr = parse_list_string(gt_s), parse_list_string(pr_s)
    if gt_s.strip() == pr_s.strip():
        return "correct"
    if not pr:
        return "parse_failure"
    if len(gt) != len(pr):
        return "wrong_goal_count"
    gi = [set(g) for g in gt]
    if all(not (set(p) & g) for p, g in zip(pr, gi)):
        near = all(min(abs(a - b) for a in p for b in g) <= 2 for p, g in zip(pr, gi) if p and g)
        return "off_by_1_2" if near else "no_overlap"
    return "partial_overlap"


def load(run, split):
    rows = [json.loads(l) for l in open(paths.runs_dir() / run / f"preds_{split}.jsonl")]
    score_rows(rows)
    for r in rows:
        r["num_goals"] = len(parse_list_string(r["ground_truth"]))
        r["order_q"] = bool(_ORDER.search(r.get("question", "")))
        r["err"] = error_type(str(r["ground_truth"]), str(r["model_output"]))
    return rows


def group(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[key(r)].append(r)
    return {k: (sum(x["exact"] for x in v) / len(v), sum(x["relaxed"] for x in v) / len(v), len(v)) for k, v in d.items()}


def table(title, names, groups, sort_key=None):
    keys = sorted({k for g in groups for k in g}, key=sort_key or str)
    lines = [f"### {title}", "", "| group | n | " + " | ".join(f"{n} exact | {n} relaxed" for n in names) + " |",
             "|---|---|" + "---|---|" * len(names)]
    for k in keys:
        n = next((g[k][2] for g in groups if k in g), 0)
        cells = []
        for g in groups:
            e, r, _ = g.get(k, (float("nan"), float("nan"), 0))
            cells += [f"{e:.3f}", f"{r:.3f}"]
        lines.append(f"| {k} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="first = main model, second = reference for drop sorting")
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--split", default="val_eval_1k")
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args()
    names = a.names or a.runs
    out = paths.REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    data = [load(r, a.split) for r in a.runs]
    md = [f"# Failure analysis ({a.split})", "", f"Order keywords: {', '.join(ORDER_WORDS)}", ""]

    by_task = [group(d, lambda r: r.get("task_id")) for d in data]
    if len(by_task) > 1:  # sort by drop from reference (2nd run) to main (1st run)
        drop = {k: by_task[1].get(k, (0,))[0] - by_task[0].get(k, (0,))[0] for k in by_task[0]}
        sk = lambda k: -drop.get(k, 0)
    else:
        sk = None
    md.append(table("Per task (sorted by drop from 2nd run to 1st)", names, by_task, sk))
    md.append(table("Per high-level category", names, [group(d, lambda r: r.get("category")) for d in data]))
    md.append(table("By number of goals", names, [group(d, lambda r: min(r["num_goals"], 3)) for d in data]))
    md.append(table("Order/time question", names, [group(d, lambda r: r["order_q"]) for d in data]))

    md.append("### Error types (wrong predictions only)\n")
    kinds = ["parse_failure", "wrong_goal_count", "no_overlap", "off_by_1_2", "partial_overlap"]
    md.append("| model | " + " | ".join(kinds) + " |")
    md.append("|---|" + "---|" * len(kinds))
    for n, d in zip(names, data):
        wrong = [r for r in d if r["err"] != "correct"]
        md.append(f"| {n} | " + " | ".join(f"{sum(r['err'] == k for r in wrong)}" for k in kinds) + " |")
    md.append("")

    md.append(f"### Five worked failure cases ({names[0]})\n")
    seen_t = set()
    for r in data[0]:
        if r["err"] != "correct" and r.get("task_id") not in seen_t:
            seen_t.add(r.get("task_id"))
            md.append(f"- **{r.get('task_id')}** ep {r.get('ep_id')}: _{r.get('question')}_  \n  GT `{r['ground_truth']}`  pred `{r['model_output']}`  ({r['err']})")
        if len(seen_t) == 5:
            break
    (out / "failure_analysis.md").write_text("\n".join(md) + "\n")
    with open(out / "per_task.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id"] + [f"{n}_{m}" for n in names for m in ("exact", "relaxed", "n")])
        for k in sorted(by_task[0], key=sk or str):
            w.writerow([k] + [x for g in by_task for x in g.get(k, ("", "", ""))])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        keys = sorted(by_task[0], key=sk or str)
        fig, ax = plt.subplots(figsize=(max(8, len(keys) * 0.3), 4))
        wdt = 0.8 / len(names)
        for i, (n, g) in enumerate(zip(names, by_task)):
            ax.bar([j + i * wdt for j in range(len(keys))], [g.get(k, (0,))[0] for k in keys], wdt, label=n)
        ax.set_xticks([j + 0.4 - wdt / 2 for j in range(len(keys))])
        ax.set_xticklabels(keys, rotation=90, fontsize=6)
        ax.set_ylabel("exact accuracy")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "per_task_exact.png", dpi=150)
    except ImportError:
        pass
    print((out / "failure_analysis.md").read_text())


if __name__ == "__main__":
    main()
