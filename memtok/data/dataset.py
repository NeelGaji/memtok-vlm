"""QA row + episode features -> model batch."""
import json
from collections import OrderedDict

import torch
from torch.utils.data import Dataset

from memtok import paths


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


class FeatureCache:
    """Tiny per-worker LRU so questions of the same episode reuse one 25 MB load."""

    def __init__(self, size=8):
        self.size = size
        self.d = OrderedDict()

    def get(self, split, ep_id, features_root=None):
        k = (split, ep_id)
        if k in self.d:
            self.d.move_to_end(k)
            return self.d[k]
        p = paths.feature_path(split, ep_id) if features_root is None else \
            (features_root / split / f"ep_id_{ep_id}.pt")
        obj = torch.load(p, map_location="cpu", weights_only=True)
        x = obj["feats"]
        self.d[k] = x
        if len(self.d) > self.size:
            self.d.popitem(last=False)
        return x


class MemTokDataset(Dataset):
    """Rows from a split jsonl (fields: uid, split, ep_id, question, answer, task_id, category...)."""

    def __init__(self, split_path, builder, num_frames=96, with_answer=True, max_rows=0, features_root=None):
        self.rows = read_jsonl(split_path)
        if max_rows:
            self.rows = self.rows[:max_rows]
        self.builder = builder
        self.num_frames = num_frames
        self.with_answer = with_answer
        self.cache = FeatureCache()
        from pathlib import Path
        self.features_root = Path(features_root) if features_root else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = self.builder.encode(r["question"], r["answer"] if self.with_answer else None)
        f = self.cache.get(r["split"], r["ep_id"], self.features_root)
        assert f.shape[0] == self.num_frames, f"{r['ep_id']}: {tuple(f.shape)}"
        x["feats"] = f
        x.update(uid=r["uid"], task_id=r.get("task_id"), category=r.get("category"), answer=r["answer"], ep_id=r["ep_id"])
        return x
