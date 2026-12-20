"""T-A2: frozen Qwen2.5-VL vision tower (ViT + patch merger) -> one feature file per episode.

    python -m memtok.features.extract --split gate
    python -m memtok.features.extract --split all --shard 0 --num_shards 4

Each frame is encoded as its own 224 x 224 image, giving an 8 x 8 grid of 64 merged tokens of width
2048. Output: $MEMTOK_ROOT/features/{train,val}/ep_id_<N>.pt = {"feats": fp16 [96, 64, 2048], "ep_id": N}.
Existing files are skipped, so a killed job can simply be resubmitted.
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from memtok import paths
from memtok.data.dataset import read_jsonl
from memtok.data.video import find_video, read_frames

SIDE = 224
NUM_FRAMES = 96
MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"

SPLIT_GROUPS = {
    "gate": ["gate_train_1k", "gate_heldout_200"],
    "all": ["gate_train_1k", "gate_heldout_200", "train_16k", "val_eval_1k"],
    "val_full": ["val_full"],
}


def resize_frames(frames):
    return [Image.fromarray(frame).convert("RGB").resize((SIDE, SIDE), Image.BICUBIC) for frame in frames]


@torch.no_grad()
def encode_frames(visual, improc, frames, device, frames_per_chunk=16):
    images = resize_frames(frames)
    dtype = next(visual.parameters()).dtype
    chunks = []
    for start in range(0, len(images), frames_per_chunk):
        batch = improc(images=images[start:start + frames_per_chunk], return_tensors="pt")
        pixel_values = batch["pixel_values"].to(device=device, dtype=dtype)
        grid_thw = batch["image_grid_thw"].to(device)
        tokens = visual(pixel_values, grid_thw=grid_thw)
        chunks.append(tokens.view(len(grid_thw), -1, tokens.shape[-1]))
    return torch.cat(chunks).to(torch.float16).cpu()


def episodes_for(group):
    seen = {}
    for split_name in SPLIT_GROUPS[group]:
        for row in read_jsonl(paths.splits_dir() / f"{split_name}.jsonl"):
            seen.setdefault((row["split"], row["ep_id"]), row.get("video"))
    return [(split, ep_id, video) for (split, ep_id), video in sorted(seen.items(), key=str)]


def load_vision_tower(device):
    from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2VLImageProcessor

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16)
    visual = model.visual.to(device).eval()
    del model
    improc = Qwen2VLImageProcessor.from_pretrained(MODEL_NAME, min_pixels=SIDE * SIDE, max_pixels=SIDE * SIDE)
    return visual, improc


class EpisodeFrames(torch.utils.data.Dataset):
    def __init__(self, episodes):
        self.episodes = episodes

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, i):
        split, ep_id, video = self.episodes[i]
        frames = read_frames(find_video(split, ep_id, video))
        if len(frames) != NUM_FRAMES:
            raise ValueError(f"{split} ep_id {ep_id}: {len(frames)} frames, expected {NUM_FRAMES}")
        return split, ep_id, frames


def save_atomic(obj, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, target)


def check_features(feats, ep_id, hidden):
    expected = (NUM_FRAMES, 64, hidden)
    if tuple(feats.shape) != expected:
        raise ValueError(f"ep_id {ep_id}: shape {tuple(feats.shape)}, expected {expected}")
    if not torch.isfinite(feats).all():
        raise ValueError(f"ep_id {ep_id}: non-finite values after fp16 cast")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="gate", choices=sorted(SPLIT_GROUPS))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--frames_per_chunk", type=int, default=16)
    args = parser.parse_args()

    episodes = episodes_for(args.split)[args.shard::args.num_shards]
    todo = [ep for ep in episodes if not paths.feature_path(ep[0], ep[1]).exists()]
    print(f"[extract] group={args.split} shard {args.shard}/{args.num_shards}: "
          f"{len(episodes)} episodes, {len(episodes) - len(todo)} done, {len(todo)} to do", flush=True)
    if not todo:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    visual, improc = load_vision_tower(device)
    hidden = visual.merger.mlp[-1].out_features
    loader = torch.utils.data.DataLoader(EpisodeFrames(todo), batch_size=None, num_workers=args.workers,
                                         prefetch_factor=2 if args.workers else None)
    started = time.time()
    for done, (split, ep_id, frames) in enumerate(loader, start=1):
        feats = encode_frames(visual, improc, np.asarray(frames), device, args.frames_per_chunk)
        check_features(feats, ep_id, hidden)
        save_atomic({"feats": feats, "ep_id": ep_id}, paths.feature_path(split, ep_id))
        if done % 10 == 0 or done == len(todo):
            rate = done / (time.time() - started)
            print(f"[extract] {done}/{len(todo)} episodes, {rate:.2f} ep/s, "
                  f"eta {(len(todo) - done) / rate / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
