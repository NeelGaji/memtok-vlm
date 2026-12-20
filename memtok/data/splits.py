"""T-A3: write data/splits/*.jsonl from the normalised rows (run once, commit the output).

    python -m memtok.data.splits --seed 0
"""
import argparse
import json
import random
from collections import defaultdict

from memtok import paths
from memtok.data.dataset import read_jsonl


def _key(ep):
    return (0, int(ep)) if str(ep).lstrip("-").isdigit() else (1, str(ep))


def by_episode(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["ep_id"]].append(r)
    return d


def take_whole_episodes(eps, groups, target):
    out, used = [], []
    for ep in eps:
        if len(out) >= target:
            break
        out.extend(groups[ep])
        used.append(ep)
    return out, used


def write(name, rows):
    p = paths.splits_dir() / f"{name}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(rows)} rows, {len({r['ep_id'] for r in rows})} episodes, {len({r['task_id'] for r in rows})} tasks")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_rows", type=int, default=16000)
    ap.add_argument("--val_rows", type=int, default=1000)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    train = read_jsonl(paths.rows_dir() / "train.jsonl")
    val = read_jsonl(paths.rows_dir() / "val.jsonl")

    g = by_episode(train)
    eps_sorted = sorted(g, key=_key)
    gate, gate_eps = take_whole_episodes(eps_sorted, g, 1000)
    write("gate_train_1k", gate[:1000])
    rest = [e for e in eps_sorted if e not in set(gate_eps)]
    held, held_eps = take_whole_episodes(rest, g, 200)
    write("gate_heldout_200", held[:200])

    # train_16k: random whole episodes until >= N rows, then top up any missing task
    eps = list(g)
    rng.shuffle(eps)
    tr, tr_eps = take_whole_episodes(eps, g, a.train_rows)
    all_tasks = {r["task_id"] for r in train}
    have = {r["task_id"] for r in tr}
    for ep in eps[len(tr_eps):]:
        missing = all_tasks - have
        if not missing:
            break
        if any(r["task_id"] in missing for r in g[ep]):
            tr.extend(g[ep])
            tr_eps.append(ep)
            have |= {r["task_id"] for r in g[ep]}
    assert not (all_tasks - have), f"tasks missing from train_16k: {all_tasks - have}"
    rng.shuffle(tr)
    write("train_16k", tr)

    # val_eval_1k: equal share per task_id
    vt = defaultdict(list)
    for r in val:
        vt[r["task_id"]].append(r)
    tasks = sorted(vt)
    base, extra = divmod(a.val_rows, len(tasks))
    bonus = set(rng.sample(tasks, extra))
    sel, short = [], 0
    for t in tasks:
        k = base + (t in bonus)
        pool = vt[t][:]
        rng.shuffle(pool)
        sel.extend(pool[:k])
        short += max(0, k - len(pool))
    if short:  # tasks with too few rows: fill from the remaining pool
        left = [r for r in val if r["uid"] not in {s["uid"] for s in sel}]
        rng.shuffle(left)
        sel.extend(left[:short])
    sel.sort(key=lambda r: (_key(r["ep_id"]), r["uid"]))  # episode order = cache-friendly eval
    write("val_eval_1k", sel)
    write("val_full", val)


if __name__ == "__main__":
    main()
