# shellcheck shell=bash
# scripts/metrics/docs.sh - sourced by scripts/update_metrics.sh. Part 4 of 5 of its
# Python program (METRICS.md sections 8 and 9, then write METRICS.md); the parts print in order and run as one program.
metrics_py_docs() {
  cat <<'PYEOF'

## 8. Tracked Documentation Audit

Core project documentation files tracked in the repository:

| File Path | Status | Role |
|---|---|---|
| `README.md` | Tracked | Project overview, quick start, and auto-generated metrics summary |
| `MANUAL.md` | Tracked | Full CLI, library, server, LightEval, and GUI reference manual |
| `STATUS.md` | Tracked | Current snapshot, capability assessment, known issues, and roadmap |
| `SAMPLES.md` | Tracked | Ten executed end-to-end walk-throughs |
| `GLOSSARY.md` | Tracked | Beginner's guide to LLM terminology |
| `METRICS.md` | Tracked | Generated software and repository metrics report |
| `AGENTS.md` | Tracked | Project rules and agent guidelines (`CLAUDE.md`/`GEMINI.md` symlinks) |
| `docs/*.md` | Tracked | Tutorials, gap report, audit report, and capability/coverage reports |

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
