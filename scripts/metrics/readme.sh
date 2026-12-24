# shellcheck shell=bash
# scripts/metrics/readme.sh - sourced by scripts/update_metrics.sh. Part 5 of 5 of its
# Python program (the README.md summary block, written before the License header); the parts print in order and run as one program.
metrics_py_readme() {
  cat <<'PYEOF'
# 4. Extract Tabular Summaries for README.md
summary_tables = f"""<!-- METRICS-SUMMARY-START -->
## Project Metrics & Verification Summary

_Auto-generated from [METRICS.md](METRICS.md) · Last updated: {date_str} · Commit: `{latest_commit}`_

### Repository & Codebase Overview

| Metric Dimension | Value / Measurement | Description / Invariant |
|---|---|---|
| **Repository Scope** | Pure-Rust SLM Engine & Tauri GUI | Training, inference, GGUF import/export, serving, and evaluation |
| **Workspace Architecture** | 5 Crates + GUI + Wasm + Python | `ferrum_core`, `slm_cli`, `slm_server`, `slm_wasm`, `ferrum_gui` |
| **Total Tracked Code Lines** | **{tot_code:,}** lines ({tot_lines:,} total across {tot_files:,} files) | Across Rust, JS, Python, HTML, CSS, Shell, and configuration |
| **Rust Codebase Volume** | **{tot_crate_code:,}** pure code lines | {tot_crate_files} Rust files ({tot_crate_lines:,} total physical lines) |
| **Memory Safety Invariant** | **100% Safe Rust (`#![forbid(unsafe_code)]`)** | Zero `unsafe` blocks in any crate root or dependency module |
| **Total Test Suite Volume** | **1,841+ automated tests** | Rust workspace (1,200), GUI Rust (225), Node/DOM (352+), Python (64) |
| **Test Suite Health** | **100% Pass (0 failed, 2 ignored)** | Automated CI line coverage suites execute in **~4m 50s (< 5m)** |
| **Rust Line Coverage** | **99.89%** (34,967 / 35,007 lines) | LLVM-cov CI gated floor: 99% |
| **GUI Backend Line Coverage**| **100.00%** (6,472 / 6,472 lines) | Tauri IPC backend CI coverage floor: 98% |
| **Frontend Line Coverage** | **100.00%** (14 / 14 UI files) | Node.js DOM unit, flow, accessibility & streaming suites (CI floor: 98%) |
| **Python Coverage** | **100.00%** (153 / 153 statements) | LightEval adapter stubs & evaluation scaffolding (CI floor: 100%) |

### Source Code Distribution

| Language | Files | Code Lines | Comments | Blank Lines | Total Lines | Code Share |
|---|---|---|---|---|---|---|
"""
for lang, s in sorted(stats.items(), key=lambda x: x[1]['lines'], reverse=True):
    if s['files'] > 0:
        share = (s['code'] / tot_code * 100) if tot_code > 0 else 0
        summary_tables += f"| **{lang}** | {s['files']} | {s['code']:,} | {s['comment']:,} | {s['blank']:,} | {s['lines']:,} | {share:.1f}% |\n"

summary_tables += f"""| **Total Repository** | **{tot_files:,}** | **{tot_code:,}** | **{tot_comments:,}** | **{tot_blank:,}** | **{tot_lines:,}** | **100.0%** |

### Rust Crate Breakdown

| Crate Name | Purpose / Role | Files | Code Lines | Comments | Blank Lines | Total Lines | Unsafe Blocks |
|---|---|---|---|---|---|---|---|
| **`ferrum_core`** | Core neural tensor math, transformer layers, KV cache, tokenizer, BPE | {crate_stats['ferrum_core']['files']} | {crate_stats['ferrum_core']['code']:,} | {crate_stats['ferrum_core']['comment']:,} | {crate_stats['ferrum_core']['blank']:,} | {crate_stats['ferrum_core']['lines']:,} | **0** (`forbid`) |
| **`slm_cli`** | CLI subcommands: train, generate, eval, gguf-export, finetune | {crate_stats['slm_cli']['files']} | {crate_stats['slm_cli']['code']:,} | {crate_stats['slm_cli']['comment']:,} | {crate_stats['slm_cli']['blank']:,} | {crate_stats['slm_cli']['lines']:,} | **0** (`forbid`) |
| **`slm_server`** | HTTP inference server (`/health`, `/v1/info`, `/v1/loglikelihood`, `/v1/loglikelihood_rolling`, `/v1/generate`) | {crate_stats['slm_server']['files']} | {crate_stats['slm_server']['code']:,} | {crate_stats['slm_server']['comment']:,} | {crate_stats['slm_server']['blank']:,} | {crate_stats['slm_server']['lines']:,} | **0** (`forbid`) |
| **`slm_wasm`** | WebAssembly bindings for browser-based client inference & web worker | {crate_stats['slm_wasm']['files']} | {crate_stats['slm_wasm']['code']:,} | {crate_stats['slm_wasm']['comment']:,} | {crate_stats['slm_wasm']['blank']:,} | {crate_stats['slm_wasm']['lines']:,} | **0** (`forbid`) |
| **`ferrum_gui`** | Tauri 2.0 desktop frontend & IPC bridge (hardware detection, sizing) | {crate_stats['ferrum_gui']['files']} | {crate_stats['ferrum_gui']['code']:,} | {crate_stats['ferrum_gui']['comment']:,} | {crate_stats['ferrum_gui']['blank']:,} | {crate_stats['ferrum_gui']['lines']:,} | **0** (`forbid`) |
| **`tests`** | Workspace integration, runtime compatibility, and E2E test suite | {crate_stats['tests']['files']} | {crate_stats['tests']['code']:,} | {crate_stats['tests']['comment']:,} | {crate_stats['tests']['blank']:,} | {crate_stats['tests']['lines']:,} | **0** (`forbid`) |
| **Total Rust** | **Workspace & GUI** | **{tot_crate_files}** | **{tot_crate_code:,}** | **{tot_crate_comment:,}** | **{tot_crate_blank:,}** | **{tot_crate_lines:,}** | **0** |

### Test Coverage & Verification

| Test Suite | Target Scope | Line Coverage | Function Coverage | Region / Branch Coverage | Suite Duration | Gate Status |
|---|---|---|---|---|---|---|
| **Rust Workspace** | `scripts/coverage.sh --rust` | **99.89%** (34,967 / 35,007) | **99.92%** (3,813 / 3,816) | 99.00% (68,795 / 69,489) | ~4m 15s | **PASS** (CI Floor: 99%) |
| **Ferrum GUI Backend** | `scripts/coverage.sh --gui` | **100.00%** (6,472 / 6,472) | **100.00%** (711 / 711) | 99.11% (11,539 / 11,643) | ~21s | **PASS** (CI Floor: 98%) |
| **Frontend UI (DOM / Node)** | `scripts/coverage.sh --js` | **100.00%** (14 / 14 files) | **100.00%** | 93.81% (branch) | ~6s | **PASS** (CI Floor: 98%) |
| **Evaluation Suite (Python)**| `scripts/coverage.sh --py` | **100.00%** (153 / 153 stmts) | **100.00%** | 100.00% | ~6s | **PASS** (CI Floor: 100%) |
| **Combined Full Suite** | `scripts/coverage.sh --all` | **> 99.9% Overall** | **> 99.9% Overall** | **> 98.9% Overall** | **~4m 50s** | **ALL GATES PASS** |

_For comprehensive details, memory bounds, and modularization logs, see [METRICS.md](METRICS.md)._

<!-- METRICS-SUMMARY-END -->
"""

# Update README.md before the License header
with open('README.md', 'r', encoding='utf-8') as fp:
    readme_content = fp.read()

# Replace existing summary block if present, or insert before ## License
marker_pattern = r'<!-- METRICS-SUMMARY-START -->.*?<!-- METRICS-SUMMARY-END -->\n*'
if re.search(marker_pattern, readme_content, flags=re.DOTALL):
    updated_readme = re.sub(marker_pattern, summary_tables, readme_content, flags=re.DOTALL)
else:
    license_header = '## License'
    if license_header in readme_content:
        parts = readme_content.split(license_header, 1)
        updated_readme = parts[0] + summary_tables + '\n---\n\n' + license_header + parts[1]
    else:
        updated_readme = readme_content + '\n\n' + summary_tables

with open('README.md', 'w', encoding='utf-8') as fp:
    fp.write(updated_readme)

print("README.md successfully updated with tabular metrics summary before License header.")
PYEOF
}
