"""Final results table: official metrics plus span metrics that penalize wide predictions, mean and std over seeds.

    python -m memtok.eval.summarize --split val_eval_1k \
        --group B1=b1 --group E-main=main-s0,main-s1,main-s2 --group A-pool=pool-s0,pool-s1,pool-s2 \
        --group C-blind=cblind-s0 --out results/summary_val_eval_1k

Span metrics score every row; an unparseable answer counts as 0 so no model gains by skipping hard questions.
  iou        |predicted frames & true frames| / |predicted frames | true frames|
  first_hit  the first predicted frame lies inside the true frames (where a robot would go first)
  width      number of distinct predicted frames
"""
import argparse
import contextlib
import csv
import io
import json
import statistics

from memtok import paths
from memtok.eval.metrics import parse_list_string, score_rows

METRICS = ["exact_acc", "relaxed_acc", "parse_fail_rate", "iou", "first_hit", "width"]


def frames(answer):
    return {i for goal in parse_list_string(answer) for i in goal}


def first_frame(answer):
    return next((goal[0] for goal in parse_list_string(answer) if goal), None)


def span_metrics(rows):
    iou, first_hit, width = [], [], []
    for row in rows:
        predicted, truth = frames(row["model_output"]), frames(row["ground_truth"])
        union = predicted | truth
        iou.append(len(predicted & truth) / len(union) if union else 0.0)
        first_hit.append(first_frame(row["model_output"]) in truth)
        width.append(len(predicted))
    return {"iou": statistics.mean(iou), "first_hit": statistics.mean(first_hit), "width": statistics.mean(width)}


def score_run(rows):
    with contextlib.redirect_stdout(io.StringIO()):
        official = score_rows(rows)
        spans = span_metrics(rows)
    return {**{k: official[k] for k in ("exact_acc", "relaxed_acc", "parse_fail_rate")}, **spans}


def load_preds(run, split):
    with open(paths.runs_dir() / run / f"preds_{split}.jsonl") as f:
        return [json.loads(line) for line in f]


def summarize_group(runs, split, exclude_tasks=()):
    scores = []
    for run in runs:
        rows = [r for r in load_preds(run, split) if r.get("task_id") not in exclude_tasks]
        scores.append(score_run(rows))
    summary = {"seeds": len(scores)}
    for metric in METRICS:
        values = [s[metric] for s in scores]
        summary[metric] = statistics.mean(values)
        summary[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
    return summary


def format_cell(summary, metric):
    if summary["seeds"] > 1:
        return f"{summary[metric]:.3f} ± {summary[metric + '_std']:.3f}"
    return f"{summary[metric]:.3f}"


def write_tables(table, out_prefix):
    header = ["model", "seeds", *METRICS]
    with open(f"{out_prefix}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header + [f"{m}_std" for m in METRICS])
        for name, s in table.items():
            writer.writerow([name, s["seeds"], *(s[m] for m in METRICS), *(s[f"{m}_std"] for m in METRICS)])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, s in table.items():
        lines.append("| " + " | ".join([name, str(s["seeds"]), *(format_cell(s, m) for m in METRICS)]) + " |")
    with open(f"{out_prefix}.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val_eval_1k")
    parser.add_argument("--group", action="append", required=True, help="NAME=run1,run2,...")
    parser.add_argument("--exclude_tasks", default="", help="comma-separated task ids to drop, e.g. task_30")
    parser.add_argument("--out", default="results/summary_val_eval_1k")
    args = parser.parse_args()
    excluded = tuple(t for t in args.exclude_tasks.split(",") if t)
    table = {}
    for spec in args.group:
        name, runs = spec.split("=", 1)
        table[name] = summarize_group(runs.split(","), args.split, excluded)
    print(write_tables(table, args.out))


if __name__ == "__main__":
    main()
