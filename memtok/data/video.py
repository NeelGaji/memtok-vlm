"""Video discovery + decoding (decord, falling back to PyAV)."""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from memtok import paths

_EP = re.compile(r"ep_id_(\d+)")


@lru_cache(maxsize=1)
def video_index():
    """Map (split, ep_id) -> mp4 path, scanning videos_raw/ and the HF snapshot.

    Split is inferred from a 'train'/'val' path component; ep_id from 'ep_id_<N>' in the file name.
    """
    idx = {}
    for base in (paths.root() / "videos_raw", paths.hf_dir()):
        if not base.exists():
            continue
        for p in base.rglob("*.mp4"):
            m = _EP.search(p.name)
            if not m:
                continue
            parts = [s.lower() for s in p.parts]
            split = "val" if any(s.startswith("val") for s in parts) else ("train" if any(s.startswith("train") for s in parts) else "?")
            idx.setdefault((split, int(m.group(1))), p)
    return idx


def find_video(split: str, ep_id, rel: str | None = None) -> Path:
    if rel:
        for base in (paths.root() / "videos_raw", paths.hf_dir()):
            for cand in [base / rel] + list(base.glob(f"*/{rel}")):
                if cand.exists():
                    return cand
    idx = video_index()
    p = idx.get((split, int(ep_id)))
    if p is None:
        raise FileNotFoundError(f"no video for split={split} ep_id={ep_id} (rel={rel})")
    return p


def num_frames(path) -> int:
    try:
        import decord
        return len(decord.VideoReader(str(path)))
    except ImportError:
        import av
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            return s.frames or sum(1 for _ in c.decode(video=0))


def read_frames(path, indices=None) -> np.ndarray:
    """Returns uint8 [N, H, W, 3]."""
    try:
        import decord
        vr = decord.VideoReader(str(path))
        idx = list(range(len(vr))) if indices is None else list(indices)
        return vr.get_batch(idx).asnumpy()
    except ImportError:
        import av
        with av.open(str(path)) as c:
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        arr = np.stack(frames)
        return arr if indices is None else arr[list(indices)]
