#!/usr/bin/env bash
# Vendors the official FindingDory metric file verbatim (spec rule 1). Run once from the repo root
# on a machine with internet (HPC login node), then commit memtok/eval/official_eval.py.
set -euo pipefail
URL=https://raw.githubusercontent.com/findingdory-benchmark/findingdory-train/main/findingdory/evaluate_llm_outputs.py
curl -fsSL "$URL" -o memtok/eval/official_eval.py
python - <<'PY'
import memtok.eval.metrics as m
assert m.OFFICIAL, "import failed: check memtok/eval/official_eval.py imports (it may need extra deps; strip only the __main__/IO part)"
print("official metrics vendored OK")
PY
