#!/usr/bin/env bash
# scripts/update_metrics.sh - generates full codebase and software metrics for METRICS.md
# and appends tabular report summaries to README.md before the License header.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# The Python program lives in five sourced parts (AGENTS.md rule 22, 100 lines per file).
PARTS=(count totals tests docs readme)
for part in "${PARTS[@]}"; do
    # shellcheck source=/dev/null
    source "$REPO_ROOT/scripts/metrics/$part.sh"
done

echo "Calculating repository statistics..."

for part in "${PARTS[@]}"; do "metrics_py_$part"; done | python3 -
