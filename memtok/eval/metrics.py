"""FindingDory offline metrics.

Rule 1 of the spec: the scoring functions must be the official ones from
findingdory-benchmark/findingdory-train `findingdory/evaluate_llm_outputs.py`
(`parse_list_string`, `calculate_relaxed_match`, exact = `gt_string == pred_string`).

Run `bash scripts/vendor_official_metrics.sh` once on HPC: it downloads that file to
memtok/eval/official_eval.py and this module then uses the official functions verbatim.
Until then a reimplementation from the spec is used and `OFFICIAL` is False; every
eval json records which one scored it. Do not report numbers with OFFICIAL=False.
"""
import ast
import json
import re
import warnings

OFFICIAL = False
try:  # pragma: no cover - depends on the vendored file
    from memtok.eval.official_eval import parse_list_string, calculate_relaxed_match  # noqa: F401
    OFFICIAL = True
except Exception:  # noqa: BLE001
    warnings.warn("official FindingDory metric code not vendored; using spec reimplementation "
                  "(run scripts/vendor_official_metrics.sh)")

    def parse_list_string(s):
        """'[[12, 13], [40]]' -> [[12, 13], [40]]; [] if it does not parse."""
        if not isinstance(s, str):
            return []
        m = re.search(r"\[\s*\[.*\]\s*\]", s, flags=re.S)
        if not m:
            return []
        try:
            v = ast.literal_eval(m.group(0))
        except Exception:  # noqa: BLE001
            return []
        if not isinstance(v, (list, tuple)) or not all(isinstance(g, (list, tuple)) for g in v):
            return []
        try:
            return [[int(i) for i in g] for g in v]
        except Exception:  # noqa: BLE001
            return []

    def calculate_relaxed_match(gt, pred):
        """Product over goals of (#pred in that goal's gt list) / (#pred); 0 if goal counts differ."""
        if len(gt) == 0 or len(gt) != len(pred):
            return 0.0
        score = 1.0
        for g, p in zip(gt, pred):
            if len(p) == 0:
                return 0.0
            gs = set(g)
            score *= sum(1 for i in p if i in gs) / len(p)
        return score


def exact_match(gt_string: str, pred_string: str) -> bool:
    return gt_string.strip() == pred_string.strip()


def score_rows(rows):
    """rows: dicts with ground_truth, model_output. Returns aggregate metrics + per-row scores."""
    n = len(rows)
    ex = rel = pf = 0.0
    for r in rows:
        gt, pr = str(r["ground_truth"]), str(r["model_output"])
        e = exact_match(gt, pr)
        pp = parse_list_string(pr)
        rl = calculate_relaxed_match(parse_list_string(gt), pp) if pp else 0.0
        r["exact"], r["relaxed"], r["parse_fail"] = bool(e), float(rl), len(pp) == 0
        ex += e
        rel += rl
        pf += len(pp) == 0
    d = max(n, 1)
    return {"n": n, "exact_acc": ex / d, "relaxed_acc": rel / d, "parse_fail_rate": pf / d, "official_metrics": OFFICIAL}


def score_file(path):
    rows = [json.loads(l) for l in open(path)]
    return score_rows(rows)
