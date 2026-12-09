#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-}" in
    --cpu) environment_project="$project_root" ;;
    --cuda) environment_project="$project_root/environments/cuda128" ;;
    *) echo 'Usage: bash scripts/setup.sh --cpu|--cuda' >&2; exit 2 ;;
esac
exec uv sync --project "$environment_project" --locked --group neural
