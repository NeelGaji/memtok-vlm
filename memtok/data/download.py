"""Download FindingDory from Hugging Face onto HPC scratch (run on a login/data-transfer node).

    python -m memtok.data.download                 # QA annotations (parent) + 96-frame videos
    python -m memtok.data.download --skip_videos   # annotations only

Annotations and videos both come from yali30/findingdory-subsampled-96: the parent repo's answers
use original long-video frame indices, while the subsampled repo's answers are positions 0..95. Zips are unpacked under $MEMTOK_ROOT/videos_raw/.
"""
import argparse
import os
import zipfile
from pathlib import Path

from memtok import paths


def tree(root: Path, depth=3, max_per_dir=8):
    lines = []
    def walk(p, d):
        if d > depth:
            return
        kids = sorted(p.iterdir()) if p.is_dir() else []
        for i, k in enumerate(kids):
            if i >= max_per_dir:
                lines.append("  " * d + f"... ({len(kids) - max_per_dir} more)")
                break
            size = f" ({k.stat().st_size/2**20:.1f} MB)" if k.is_file() else "/"
            lines.append("  " * d + k.name + size)
            if k.is_dir():
                walk(k, d + 1)
    walk(root, 0)
    return "\n".join(lines)


def main():
    from huggingface_hub import snapshot_download

    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="yali30/findingdory-subsampled-96")
    ap.add_argument("--dataset", default="yali30/findingdory-subsampled-96")
    ap.add_argument("--skip_videos", action="store_true")
    a = ap.parse_args()
    root = paths.root()
    root.mkdir(parents=True, exist_ok=True)
    ann_dir = paths.hf_dir() / a.annotations.split("/")[-1]
    print(f"[download] annotations {a.annotations} -> {ann_dir}", flush=True)
    snapshot_download(a.annotations, repo_type="dataset", local_dir=str(ann_dir),
                      ignore_patterns=["*.zip", "*.mp4", "*.tar", "*.tar.gz"])
    print(tree(ann_dir))
    if a.skip_videos:
        return
    vid_dir = paths.hf_dir() / a.dataset.split("/")[-1]
    print(f"[download] videos {a.dataset} -> {vid_dir}", flush=True)
    snapshot_download(a.dataset, repo_type="dataset", local_dir=str(vid_dir), max_workers=8)
    print(tree(vid_dir))
    out = root / "videos_raw"
    out.mkdir(exist_ok=True)
    for z in sorted(vid_dir.rglob("*.zip")):
        marker = out / (z.stem + ".unzipped")
        if marker.exists():
            continue
        print(f"[download] unzip {z} -> {out}", flush=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)
        marker.touch()
    n = sum(1 for _ in out.rglob("*.mp4")) + sum(1 for _ in vid_dir.rglob("*.mp4"))
    print(f"[download] mp4 files found: {n}")
    print(tree(out))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    main()
