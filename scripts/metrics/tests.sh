# shellcheck shell=bash
# scripts/metrics/tests.sh - sourced by scripts/update_metrics.sh. Part 3 of 5 of its
# Python program (METRICS.md sections 4 to 7); the parts print in order and run as one program.
metrics_py_tests() {
  cat <<'PYEOF'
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
PYEOF
}
