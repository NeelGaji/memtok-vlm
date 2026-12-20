"""All filesystem locations. Code lives in the repo; data lives under $MEMTOK_ROOT."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def root() -> Path:
    r = os.environ.get("MEMTOK_ROOT")
    if r:
        return Path(r)
    scratch = os.environ.get("SCRATCH")
    if scratch:
        return Path(scratch) / "memtok"
    return REPO / "_local_root"


def hf_dir() -> Path:
    return root() / "hf"  # snapshot of the HF dataset repo


def videos_dir(split: str) -> Path:
    return root() / "videos" / split


def features_dir(split: str) -> Path:
    return root() / "features" / split


def runs_dir() -> Path:
    return root() / "runs"


def rows_dir() -> Path:
    """Normalised QA rows (all train / val rows) written by memtok.data.verify."""
    return root() / "rows"


def splits_dir() -> Path:
    return REPO / "data" / "splits"


def feature_path(split: str, ep_id) -> Path:
    return features_dir(split) / f"ep_id_{ep_id}.pt"
