"""T-A1: verify the data and write normalised QA rows + docs/data_verification.md.

    python -m memtok.data.verify [--max_videos N]

Writes $MEMTOK_ROOT/rows/{train,val}.jsonl with fields
  uid, split, ep_id, video, question, answer, task_id, category, category_low, num_interactions, num_goals
Stops loudly (spec rule 9) if a check fails; it never remaps indices.
"""
import argparse
import json
import random
import statistics
import sys
from collections import Counter, defaultdict

from memtok import paths
from memtok.eval.metrics import parse_list_string

CANDIDATES = {
    "ep_id": ["ep_id", "episode_id", "eps_id", "episode"],
    "video": ["video", "video_path", "video_file", "path"],
    "question": ["question", "query", "prompt"],
    "answer": ["answer", "answers", "gt", "ground_truth", "label"],
    "task_id": ["task_id", "task", "task_name", "task_type"],
    "num_interactions": ["num_interactions", "number_of_interactions", "n_interactions", "interactions"],
}


def pick(cols, key):
    low = {c.lower(): c for c in cols}
    for c in CANDIDATES[key]:
        if c in low:
            return low[c]
    return None


ANNOTATIONS_REPO = "yali30/findingdory-subsampled-96"
NOT_IN_VIDEO = [[-1]]


def load_annotations():
    import datasets

    ann_dir = paths.hf_dir() / ANNOTATIONS_REPO.split("/")[-1]
    ds = datasets.load_dataset(str(ann_dir)) if ann_dir.exists() else datasets.load_dataset(ANNOTATIONS_REPO)
    out = {}
    for name in ds:
        split = "val" if name.startswith("val") else ("train" if name.startswith("train") else name)
        out[split] = ds[name]
    return out


def answer_str(a):
    """Keep the dataset's exact string; only serialise if the field is not already a string."""
    if isinstance(a, str):
        return a
    return json.dumps(a).replace(",", ", ").replace(",  ", ", ")


def normalise(split, d, report):
    cols = d.column_names
    m = {k: pick(cols, k) for k in CANDIDATES}
    cats = [c for c in cols if "categor" in c.lower()]
    report.append(f"- `{split}` columns: {cols}")
    report.append(f"- `{split}` column mapping: {m}; category columns: {cats}")
    missing = [k for k in ("ep_id", "question", "answer", "task_id") if m[k] is None]
    if missing:
        sys.exit(f"STOP: cannot find columns {missing} in {split}: {cols}. Fix CANDIDATES in verify.py.")
    high = next((c for c in cats if "high" in c.lower()), cats[0] if cats else None)
    low = next((c for c in cats if "low" in c.lower()), None)
    rows = []
    for i, r in enumerate(d):
        a = answer_str(r[m["answer"]])
        ep = r[m["ep_id"]]
        try:
            ep = int(str(ep).replace("ep_id_", ""))
        except ValueError:
            pass
        rows.append({"uid": f"{split}_{i}", "split": split, "ep_id": ep,
                     "video": r[m["video"]] if m["video"] else None, "question": r[m["question"]], "answer": a,
                     "task_id": str(r[m["task_id"]]), "category": r[high] if high else None,
                     "category_low": r[low] if low else None,
                     "num_interactions": r[m["num_interactions"]] if m["num_interactions"] else None,
                     "num_goals": len(parse_list_string(a))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_videos", type=int, default=0, help="0 = check every needed video's frame count")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rep = ["# Data verification (T-A1)", ""]
    ok = True
    ann = load_annotations()
    paths.rows_dir().mkdir(parents=True, exist_ok=True)
    all_rows = {}
    for split in ("train", "val"):
        if split not in ann:
            sys.exit(f"STOP: split {split} not found; have {list(ann)}")
        rows = normalise(split, ann[split], rep)
        all_rows[split] = rows
        with open(paths.rows_dir() / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    rep += ["", "## Check 1: answers parse and indices in 0..95", ""]
    for split, rows in all_rows.items():
        parsed = {r["uid"]: parse_list_string(r["answer"]) for r in rows}
        bad_parse = [uid for uid, goals in parsed.items() if not goals]
        not_in_video = [r for r in rows if parsed[r["uid"]] == NOT_IN_VIDEO]
        idx = [i for goals in parsed.values() if goals != NOT_IN_VIDEO for g in goals if g != [-1] for i in g]
        out_of_range = sum(1 for i in idx if not 0 <= i <= 95)
        good = not bad_parse and out_of_range == 0
        ok &= good
        rep.append(f"- [{'x' if good else ' '}] {split}: {len(rows)} rows, parse failures {len(bad_parse)} "
                   f"(e.g. {bad_parse[:3]}), indices min {min(idx) if idx else None} max {max(idx) if idx else None}, "
                   f"out of range {out_of_range}")
        tasks = Counter(r["task_id"] for r in not_in_video).most_common()
        rep.append(f"  - `[[-1]]` (target not in video, kept as a valid answer): {len(not_in_video)} rows; by task {tasks}")
        sample = [r["answer"] for r in rows[:3]]
        rep.append(f"  - answer string examples (exact format matters for exact match): {sample}")

    rep += ["", "## Check 2: every video decodes to exactly 96 frames", ""]
    from memtok.data.video import find_video, num_frames, read_frames
    eps = sorted({(r["split"], r["ep_id"], r["video"]) for rows in all_rows.values() for r in rows},
                 key=lambda x: (x[0], str(x[1])))
    rng = random.Random(a.seed)
    check = eps if not a.max_videos else rng.sample(eps, min(a.max_videos, len(eps)))
    counts, missing = Counter(), []
    for s, ep, rel in check:
        try:
            counts[num_frames(find_video(s, ep, rel))] += 1
        except FileNotFoundError:
            missing.append((s, ep))
    good = not missing and set(counts) == {96}
    ok &= good
    rep.append(f"- [{'x' if good else ' '}] checked {len(check)}/{len(eps)} episodes; frame-count histogram {dict(counts)}; "
               f"missing videos {len(missing)} (e.g. {missing[:3]})")

    rep += ["", "## Check 3: printed index on frame k equals k (5 random episodes)", "",
            "Crops saved to docs/verify_crops/. **A human must look at them and tick this box.**", ""]
    from PIL import Image
    crop_dir = paths.REPO / "docs" / "verify_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    res = None
    for s, ep, rel in rng.sample([e for e in eps if (e[0], e[1]) not in set(missing)], 5):
        fr = read_frames(find_video(s, ep, rel), [0, 17, 50, 95])
        res = fr.shape[1:3]
        h, w = fr.shape[1:3]
        for k, f in zip([0, 17, 50, 95], fr):
            Image.fromarray(f[: h // 6, : w // 2]).save(crop_dir / f"{s}_ep{ep}_k{k}.png")
        rep.append(f"- {s} ep {ep}: frames 0, 17, 50, 95 -> `docs/verify_crops/{s}_ep{ep}_k*.png`")
    rep.append("- [ ] printed index == k on all 20 crops (tick after looking)")

    rep += ["", "## Check 4: stats", ""]
    for split, rows in all_rows.items():
        per_ep = Counter(r["ep_id"] for r in rows)
        v = list(per_ep.values())
        tasks = Counter(r["task_id"] for r in rows)
        goals = Counter(r["num_goals"] for r in rows)
        rep.append(f"- {split}: {len(per_ep)} episodes, QA rows/episode mean {statistics.mean(v):.1f} min {min(v)} max {max(v)}; "
                   f"{len(tasks)} tasks; goals histogram {dict(sorted(goals.items()))}")
        cats = defaultdict(int)
        for r in rows:
            cats[r["category"]] += 1
        rep.append(f"  - high-level category counts: {dict(cats)}")
    rep.append(f"- native frame resolution (H, W): {res}")
    rep += ["", f"**Automatic checks: {'PASS' if ok else 'FAIL — stop and report to Dev A (spec rule 9)'}**"]
    out = paths.REPO / "docs" / "data_verification.md"
    out.write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
