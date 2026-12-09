#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-}" in
    --cpu) environment_project="$project_root" ;;
    --cuda) environment_project="$project_root/environments/cuda128" ;;
    *) echo 'Usage: bash scripts/run.sh --cpu|--cuda COMMAND [ARGS...]' >&2; exit 2 ;;
esac
shift
cd "$project_root"
unset VIRTUAL_ENV
exec uv run --project "$environment_project" --locked --group neural -- "$@"
