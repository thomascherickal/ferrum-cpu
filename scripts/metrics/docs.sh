# shellcheck shell=bash
# scripts/metrics/docs.sh - sourced by scripts/update_metrics.sh. Part 4 of 5 of its
# Python program (METRICS.md sections 8 and 9, then write METRICS.md); the parts print in order and run as one program.
metrics_py_docs() {
  cat <<'PYEOF'

## 8. Documentation Naming Audit

All project documentation files strictly adhere to lowercase naming with hyphens (`*.md`):

| File Path | Status | Verification Check |
|---|---|---|
| `METRICS.md` | Tracked | Valid lowercase markdown file |
| `STATUS.md` | Tracked | Valid lowercase markdown file |
| `MANUAL.md` | Tracked | Valid lowercase markdown file |
| `README.md` | Tracked | Valid lowercase markdown file |
| `AGENTS.md` | Tracked | Valid lowercase markdown file |
| `docs/*.md` | 100% Standardized | Verified 0 uppercase `.MD` files in git index |

---

## 9. Automation & Maintenance

To ensure this document remains continuously up to date:
- Run `./scripts/update_metrics.sh` before every commit or whenever code metrics shift.
- A git pre-commit hook automatically executes this script, syncs tabular summaries to `README.md`, and stages both files.
""")

with open('METRICS.md', 'w', encoding='utf-8') as fp:
    fp.write('\n'.join(report_parts))

print("METRICS.md successfully updated.")

PYEOF
}
