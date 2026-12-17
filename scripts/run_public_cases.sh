#!/usr/bin/env bash
# Runs the four required commands from the brief (section 9) and writes results/ and logs/sample/.
# Uses whatever LLM_PROVIDER is set in .env (or the environment).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
SESSION=results/session.json
rm -f "$SESSION"
mkdir -p results logs/sample

$PY run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." \
  --out results/result_A.json --session "$SESSION" --log logs/sample/run_A.jsonl
$PY run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." \
  --out results/result_B.json --session "$SESSION" --log logs/sample/run_B.jsonl
$PY run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." \
  --out results/result_B_clearance.json --session "$SESSION" --log logs/sample/run_B_clearance.jsonl
$PY run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." \
  --out results/result_C.json --log logs/sample/run_C.jsonl
rm -f "$SESSION"
