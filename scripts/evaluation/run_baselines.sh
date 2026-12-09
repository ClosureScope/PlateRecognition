#!/usr/bin/env bash
# No default inference. Explicit action/model required; run also needs --allow-test.
set -euo pipefail
baseline_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ $# -lt 1 ]]; then
  echo 'Usage: run_baselines.sh setup|prepare|verify|check|run|summarize [--model NAME] [--allow-test] [options]' >&2
  exit 2
fi
baseline_action="$1"
shift
if [[ "$baseline_action" == setup ]]; then
  uv sync --frozen --project "$baseline_root/environments/baselines"
  uv sync --frozen --project "$baseline_root/environments/paddle-baseline"
  exec "$baseline_root/environments/baselines/.venv/bin/python" "$baseline_root/scripts/evaluation/setup_baselines.py" "$@"
fi
baseline_model=''
baseline_previous=''
for baseline_arg in "$@"; do
  if [[ "$baseline_previous" == --model ]]; then baseline_model="$baseline_arg"; fi
  if [[ "$baseline_arg" == --model=* ]]; then baseline_model="${baseline_arg#--model=}"; fi
  baseline_previous="$baseline_arg"
done
baseline_profile=baselines
if [[ "$baseline_model" == ppvehicle ]]; then baseline_profile=paddle-baseline; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FLAGS_enable_pir_api=0 PYTHONDONTWRITEBYTECODE=1
exec "$baseline_root/environments/$baseline_profile/.venv/bin/python" -u "$baseline_root/scripts/evaluation/baselines.py" "$baseline_action" "$@"
