"""Score gate checks G2-G4 from two finished runs (G1 is memtok.g1_check).

    python -m memtok.gate_report --real gate-s0 --blind gate-blind-s0 [--stage 1]
"""
import argparse
import json
from statistics import mean

from memtok import paths


def load(run, stage):
    d = paths.runs_dir() / run
    log = [json.loads(l) for l in open(d / "train_log.jsonl")]
    steps = [r for r in log if r.get("stage") == stage and "loss" in r]
    held = [r["heldout_loss"] for r in log if r.get("stage") == stage and "heldout_loss" in r]
    ev = {}
    for p in d.glob("eval_*.json"):
        ev[p.stem] = json.load(open(p))
    return steps, (held[-1] if held else None), ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--blind", required=True)
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--window", type=int, default=50)
    a = ap.parse_args()
    w = a.window
    rs, rh, rev = load(a.real, a.stage)
    bs, bh, bev = load(a.blind, a.stage)
    first, last = mean(r["loss"] for r in rs[:w]), mean(r["loss"] for r in rs[-w:])
    blast = mean(r["loss"] for r in bs[-w:])
    g2 = last <= 0.7 * first
    g3 = blast >= 1.05 * last
    g3_held = (bh is not None and rh is not None and bh >= 1.05 * rh)
    tps = mean(r["tokens_per_s"] for r in rs[-w:])
    peak = max(r["peak_mem_gb"] for r in rs)
    hours_per_step = rs[-1]["elapsed_s"] / len(rs) / 3600
    rep = {
        "steps": len(rs),
        "G2": {"first_mean": first, "last_mean": last, "ratio": last / first, "pass": g2},
        "G3_train": {"real_last": last, "blind_last": blast, "blind_over_real": blast / last, "pass": g3},
        "G3_heldout": {"real": rh, "blind": bh, "blind_over_real": (bh / rh) if (bh and rh) else None, "pass": g3_held},
        "G4": {"tokens_per_s": tps, "peak_mem_gb": peak, "sec_per_opt_step": hours_per_step * 3600},
        "eval_real": rev, "eval_blind": bev,
    }
    rep["GATE_PASS_spec"] = g2 and g3  # spec definition (train loss)
    rep["GATE_PASS_strict"] = g2 and g3 and g3_held  # also on held-out episodes (memorisation-proof)
    print(json.dumps(rep, indent=2))
    out = paths.REPO / "results" / f"gate_report_{a.real}.json"
    out.write_text(json.dumps(rep, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
