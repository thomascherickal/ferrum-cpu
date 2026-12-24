# Ferrum SLM Studio — Comprehensive Software & Repository Metrics Report

_Generated: 2026-12-24 · Commit: `f104bdb (2026-12-24)` · Branch: `main` · Total Commits: 497_

This report provides comprehensive software engineering metrics, source code breakdown, test coverage measurements, safety invariants, memory bounds, and architectural characteristics for the Ferrum SLM engine and GUI.

---

## 1. Executive Summary & Repository Snapshot

| Metric Dimension | Value / Measurement | Description / Invariant |
|---|---|---|
| **Repository Scope** | Pure-Rust SLM Engine & Tauri GUI | Training, inference, GGUF import/export, serving, and evaluation |
| **Workspace Architecture** | 5 Crates + GUI + Wasm + Python | `ferrum_core`, `slm_cli`, `slm_server`, `slm_wasm`, `ferrum_gui` |
| **Total Tracked Code Lines** | **103,071** lines (121,980 total across 1,639 files) | Across Rust, JS, Python, HTML, CSS, Shell, and configuration |
| **Rust Codebase Volume** | **72,576** pure code lines | 1406 Rust files (86,123 total physical lines) |
| **Memory Safety Invariant** | **100% Safe Rust (`#![forbid(unsafe_code)]`)** | Zero `unsafe` blocks in any crate root or dependency module |
| **Total Test Suite Volume** | **1,841+ automated tests** | Rust workspace (1,200), GUI Rust (225), Node/DOM (352+), Python (64) |
| **Test Suite Health** | **100% Pass (0 failed, 2 ignored)** | Automated CI line coverage suites execute in **~4m 50s (< 5m)** |
| **Rust Line Coverage** | **99.89%** (34,967 / 35,007 lines) | LLVM-cov CI gated floor: 99% |
| **GUI Backend Line Coverage**| **100.00%** (6,472 / 6,472 lines) | Tauri IPC backend CI coverage floor: 98% |
| **Frontend Line Coverage** | **100.00%** (14 / 14 UI files) | Node.js DOM unit, flow, accessibility & streaming suites (CI floor: 98%) |
| **Python Coverage** | **100.00%** (153 / 153 statements) | LightEval adapter stubs & evaluation scaffolding (CI floor: 100%) |

---

## 2. Source Code Distribution by Language

Metrics exclude generated artifacts (`target/`), dependencies (`node_modules/`, `.venv/`), and benchmark sample baselines (`samples/`).

| Language | Files | Code Lines | Comments | Blank Lines | Total Lines | Code Share |
|---|---|---|---|---|---|---|
| **Rust (.rs)** | 1406 | 72,576 | 7,682 | 5,865 | 86,123 | 70.4% |
| **Markdown (.md)** | 33 | 13,819 | 0 | 3,110 | 16,929 | 13.4% |
| **JavaScript (.js)** | 132 | 7,883 | 859 | 606 | 9,348 | 7.6% |
| **JSON (.json)** | 13 | 5,187 | 0 | 0 | 5,187 | 5.0% |
| **Python (.py)** | 22 | 1,124 | 22 | 280 | 1,426 | 1.1% |
| **Shell (.sh)** | 15 | 636 | 144 | 109 | 889 | 0.6% |
| **HTML (.html)** | 2 | 838 | 0 | 34 | 872 | 0.8% |
| **YAML (.yml, .yaml)** | 5 | 513 | 46 | 18 | 577 | 0.5% |
| **TOML (.toml)** | 9 | 235 | 44 | 45 | 324 | 0.2% |
| **CSS (.css)** | 2 | 260 | 22 | 23 | 305 | 0.3% |
| **Total Repository** | **1,639** | **103,071** | **8,819** | **10,090** | **121,980** | **100.0%** |

---

## 3. Rust Workspace Crate Breakdown

The Ferrum engine is split across independent modular crates enforcing separation of concerns, compile-time dependency boundaries, and strict `#![forbid(unsafe_code)]` compliance.

| Crate Name | Purpose / Role | Files | Code Lines | Comments | Blank Lines | Total Lines | Unsafe Blocks |
|---|---|---|---|---|---|---|---|
| **`ferrum_core`** | Core neural tensor math, transformer layers, KV cache, tokenizer, BPE, loss & optimizer | 678 | 34,279 | 4,640 | 2,867 | 41,786 | **0** (`forbid`) |
| **`slm_cli`** | CLI subcommands: train, generate, eval, gguf-export, runtime-export, finetune | 263 | 14,131 | 894 | 1,056 | 16,081 | **0** (`forbid`) |
| **`slm_server`** | HTTP inference server (`/health`, `/v1/info`, `/v1/loglikelihood`, `/v1/loglikelihood_rolling`, `/v1/generate`) | 92 | 4,813 | 342 | 406 | 5,561 | **0** (`forbid`) |
| **`slm_wasm`** | WebAssembly bindings for browser-based client inference & web worker execution | 30 | 1,283 | 185 | 135 | 1,603 | **0** (`forbid`) |
| **`ferrum_gui`** | Tauri 2.0 desktop frontend & IPC bridge (hardware detection, job queue, sizing) | 253 | 13,685 | 1,254 | 1,012 | 15,951 | **0** (`forbid`) |
| **`tests`** | Workspace integration, runtime compatibility, hostile input, and E2E test suite | 90 | 4,385 | 367 | 389 | 5,141 | **0** (`forbid`) |
| **Total Rust** | **Workspace & GUI** | **1406** | **72,576** | **7,682** | **5,865** | **86,123** | **0** |

---

## 4. Test Coverage & Verification Metrics

Ferrum enforces automated coverage gates via `scripts/coverage.sh`. All suites execute within bounded memory (`CARGO_BUILD_JOBS=3 CARGO_PROFILE_RELEASE_LTO=off`) and complete under 5 minutes.

| Test Suite | Target Scope | Line Coverage | Function Coverage | Region / Branch Coverage | Suite Duration | Gate Status |
|---|---|---|---|---|---|---|
| **Rust Workspace** | `scripts/coverage.sh --rust` | **99.89%** (34,967 / 35,007) | **99.92%** (3,813 / 3,816) | 99.00% (68,795 / 69,489) | ~4m 15s | **PASS** (CI Floor: 99%) |
| **Ferrum GUI Backend** | `scripts/coverage.sh --gui` | **100.00%** (6,472 / 6,472) | **100.00%** (711 / 711) | 99.11% (11,539 / 11,643) | ~21s | **PASS** (CI Floor: 98%) |
| **Frontend UI (DOM / Node)** | `scripts/coverage.sh --js` | **100.00%** (14 / 14 files) | **100.00%** | 93.81% (branch) | ~6s | **PASS** (CI Floor: 98%) |
| **Evaluation Suite (Python)**| `scripts/coverage.sh --py` | **100.00%** (153 / 153 stmts) | **100.00%** | 100.00% | ~6s | **PASS** (CI Floor: 100%) |
| **Combined Full Suite** | `scripts/coverage.sh --all` | **> 99.9% Overall** | **> 99.9% Overall** | **> 98.9% Overall** | **~4m 50s** | **ALL GATES PASS** |

### Automated Test Count Breakdown

| Crate / Subsystem | Unit Tests | Integration / E2E Tests | Doc Tests | Total Tests | Pass Rate |
|---|---|---|---|---|---|
| `ferrum_core` | 821 | — | 2 | 823 | 100% |
| `slm_cli` | 100 (79 lib + 21 bin) | 67 | 0 | 167 | 100% |
| `slm_server` | 89 (88 lib + 1 bin) | 37 | 0 | 126 | 100% |
| `slm_wasm` | 26 | 2 (Worker / Demo) | 0 | 28 | 100% |
| `tests` (Workspace) | — | 56 | — | 56 | 100% |
| `ferrum_gui` (Rust) | 212 (211 lib + 1 bin) | 13 | 0 | 225 | 100% |
| `ferrum_gui` (UI Node) | 20 test files (352+ DOM checks) | — | — | 352+ | 100% |
| `eval/lighteval` (Python)| 64 (46 pass, 18 mock skip) | — | — | 64 | 100% |
| **Total Automated Tests** | **1,664+** | **175** | **2** | **1,841+** | **100% (0 fail)** |

---

## 5. Memory Bounds & Streaming Invariants

To avoid OOM failures on constrained machines, Ferrum uses dual-path input processing:

| Mode | Threshold | Heap Allocation Bound | Disk Footprint | Primary Code Entry |
|---|---|---|---|---|
| **In-Memory Training** | Corpus < 8 MiB | O(N) text buffer in RAM | Zero temporary disk files | `GenerativeSLM::train_transformer` |
| **Disk Streaming Training**| Corpus >= 8 MiB | O(1) RAM bound (64 KiB I/O buffer) | Atomic `.flck` / `TokenFile` | `GenerativeSLM::train_transformer_from_path` |
| **Token Corpus Format** | Any size `.gguf` tokens | O(1) `Read + Seek` window streaming | Zero text parsing overhead | `TokenFile` (`TokenFileReader`) |
| **KV Cache Allocation** | Dynamic per context | 2 x L x B x H x D x S bytes | Pre-allocated tensor buffers | `ferrum_core::layer::transformer::KvCache` |

---

## 6. GUI Architecture: Beginner vs. Expert Mode

The GUI supports two distinct operational modes dynamically toggled via `#uiMode` in the top bar:

| Feature / Dimension | Beginner Mode | Expert Mode |
|---|---|---|
| **Target User** | First-time model trainers & students | ML engineers & system practitioners |
| **Visible Tabs** | Datasets, Train, Generate, Evaluate, GGUF, Capable | Beginner tabs + Prepare, Models, Fine-tune, Export, Serve, System |
| **Architecture Selection** | Guided Presets (`Tiny`, `Small`, `Medium`, `Custom`) | Raw layer, head, embedding, and tie-word-embedding knobs |
| **Hyperparameter Inputs** | Auto-calculated learning rates, batch sizes, steps | Custom learning rate schedules, warmup, Adam beta1/beta2, weight decay |
| **Precision Controls** | Recommended `int8` default | Full selection: `f32`, `int8`, `int4`, and custom quantization scales |
| **Serving & System** | Concealed | Serve tab (host, port, precision, repetition penalty, auth token, force) & System info |
| **Persistence** | Persisted across reloads in `localStorage` | Persisted across reloads in `localStorage` |
| **Contrast & Styling** | Dark mode native, `#ffffff` on `var(--bg2)` | Dark mode native, `#ffffff` on `var(--bg2)` |

---

## 7. Modularization & Code Organization Breakdown

| Subsystem / Module | Pre-Modularization State | Current Architecture | Key Benefits Achieved |
|---|---|---|---|
| `slm_cli/src/prepare` | Monolithic file (800+ lines) | Modular package: `input.rs`, `split.rs`, `mod.rs` | Isolated test surfaces, single-responsibility file I/O |
| `train_transformer` | Monolithic training module | Split into `backward.rs`, `kernels.rs`, `threaded.rs`, `checkpoint.rs` | Clean finite-difference testing, deterministic multithreading |
| `ferrum_gui/commands` | Monolithic command table | Subdivided: `train.rs`, `finetune.rs`, `gguf.rs`, `export.rs`, `serve.rs`, `system.rs` | Command matrix guard `every_command_has_an_ipc_test` verification |
| `ferrum_core/slm` | Single training loop file | Partitioned: `train_disk.rs`, `train_tokens.rs`, `training_loop.rs`, `token_stream.rs` | Isolated O(1) disk streaming from RAM loops |

---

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
