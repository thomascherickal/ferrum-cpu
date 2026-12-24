# AGENTS.md

Project-wide rules and automation standards for all coding agents and contributors.

## 1. Testing & Coverage

- **100% Test & Code Coverage**: Maintain 100% test pass rate and 100% code coverage before any commit.
- **Core Test Scope**: Tests must cover:
  - Functional scenarios
  - Edge-case scenarios
  - Regression scenarios
- **Expanded Test Categories** (introduce and maintain as the project grows):
  - **Unit tests** (isolated component/function behavior)
  - **Integration tests** (interactions between modules, services, and data layers)
  - **Smoke tests** (fast sanity checks verifying critical paths work after builds/deployments)
  - **End-to-end (E2E) tests** (full user-facing workflows across the entire stack)
  - **Performance & load tests** (latency, throughput, and behavior under expected/peak load)
  - **Security tests** (authentication, authorization, input validation, and vulnerability checks)
- **Test Suite Runtime Limit**: Optimize the complete test suite so that it never takes more than **30 minutes** to run.
- **Live Test Timing**: Maintain `test-time-report.md` in every repository to record live execution times for all tests and suites, flagging slow tests for optimization.
- **Commit Gate**: Enforce a commit/CI gate that blocks commits and merges if any test fails, if code coverage drops below 100%, or if the test suite exceeds the 30-minute limit.

## 2. Code Quality, Modularity & Optimization

- **File Size Limit**: No source code or test file may exceed **100 lines** (does not apply to non-code files such as markup, JSON, Markdown, or other data/config files). Split larger files into smaller, coherent modules.
- **Design Principles**: Strictly enforce **DRY** (Don't Repeat Yourself) and **SOLID** principles.
- **Duplicate Code Detection**: Continuously scan for and eliminate duplicate code.
- **Per-Commit Code Optimization**: On every commit, review and optimize the code to check whether it can run faster and remove any unnecessary, redundant, or dead blocks of code.
- **Language-Specific Tooling**: Suggest, install, and configure appropriate linters, formatters, type checkers, and static analysis tools for the project's language(s).

## 3. Resource Management & Performance

- **CPU & GPU Profiling**: Profile CPU and GPU usage during builds, test runs, and runtime execution to detect bottlenecks and prevent system overload.
- **Profile Reporting**: Store and keep CPU and GPU profile results up to date in `system-profile.md`.

## 4. Documentation & Project Files

Every project must include and keep up to date (after every commit):

- `readme.md` (both full documentation and a quick-start guide)
- `next-steps.md` (reusable post-commit/push checklist)
- `metrics.md` (project health, coverage, performance, quality metrics, and a tabular line-count report grouped by languages, formats, and test suites, with group totals and the total number of lines in the project)
- `test-time-report.md` (live timing report tracking how long all tests take to run)
- `system-profile.md` (CPU and GPU profiling results and resource-usage trends)

> **Naming Convention**: Name all Markdown files in lowercase `kebab-case` (e.g., `readme.md`, `next-steps.md`, `metrics.md`, `test-time-report.md`, `system-profile.md`), keeping uppercase only where strictly required by external tools (`AGENTS.md`, `GEMINI.md`, `CLAUDE.md`, `SKILL.md`).

- **Mermaid Diagrams**: Every documentation page must include **1 useful colored Mermaid diagram** (without text overflowing) for every **200 words**.

## 5. Licensing

- **License**: dual, the **Server Side Public License v1.0** (`LICENSE-SSPL.txt`) or a **commercial license** from **Thomas Cherickal** (`LICENSE`). (User decision 2026-11-30, replacing the template default AGPL-v3; rule 22.)

## 6. Automation

- Automate all of the above—testing across all applicable categories, 100% coverage verification, 30-minute test-suite runtime enforcement, live `test-time-report.md` updates, 100-line file-length checks (source code and test files only), documentation Mermaid diagram checks (1 colored, non-overflowing diagram per 200 words), duplicate-code detection, per-commit optimization checks, linting/formatting, CPU/GPU profiling (`system-profile.md`), commit gates, and documentation/metrics updates—via Git hooks and CI/CD pipelines.

## 7. Post-Commit / Post-Push Checklist (`next-steps.md`)

Run the following steps after each commit/push:

1. Verify all functional, edge-case, regression, and applicable expanded tests (unit, integration, smoke, E2E, performance/load, security) pass.
2. Confirm 100% code coverage with zero regressions.
3. Verify the complete test suite runs in under 30 minutes and update `test-time-report.md` with live timings.
4. Verify no source code or test file exceeds 100 lines (non-code files such as markup, JSON, and Markdown are excluded) and that documentation pages include 1 useful colored Mermaid diagram without text overflowing every 200 words.
5. Run duplicate-code detection, review for per-commit performance optimizations, and remove any unnecessary or dead code blocks.
6. Run language-specific linters, formatters, and static analysis checks (DRY/SOLID compliance).
7. Profile CPU and GPU usage, verify no resource overload or performance regressions, and update `system-profile.md`.
8. Confirm the commit/CI gate passed cleanly.
9. Update `metrics.md` with the latest test, coverage, performance metrics, and the tabular line-count report (grouped by languages, formats, and test suites, with group totals and total project lines).
10. Update `readme.md` (full docs and quick-start) to reflect any changes.
11. Review and update `next-steps.md` with any follow-up actions for the next iteration.
12. After all that is done, commit or push the changes to the repository.

---

## Project-Specific Rules & Context

# Ferrum

A pure-Rust engine for training, running, serving, and evaluating small causal
Transformer language models (SLMs) on the CPU, plus GGUF import, fine-tuning,
and export for Llama/Qwen checkpoints. Ferrum's own SLMs are GPT-2-architecture
GGUF files that run in llama.cpp, Ollama, and LM Studio. Overview in
`README.md`, usage in `MANUAL.md`, walk-throughs in `SAMPLES.md`, current state
/ known issues / roadmap / compatibility record in `STATUS.md`.

> `CLAUDE.md` and `GEMINI.md` are symlinks to `AGENTS.md`, so all three cannot drift. Edit
> `AGENTS.md` only; never replace the symlinks with regular files.

## Working rules

Every rule the user has given for this repo. They override defaults and
skills. When the user states a new rule, add it here.

1. **Commit after every completed feature.** A feature is complete when its
   tests are in, the full suite passes (`cargo test --workspace --release`,
   clippy `-D warnings`, fmt, and for GUI work the checks in Commands), and its
   docs are updated. Then make one commit with a Conventional-style subject.
   Never commit a half-done feature or a red tree, and never batch several
   finished features into one commit. Keep features modular: one concern per
   module and per commit, with a small public surface.
2. **Unlimited agents allowed (2026-12-24).** Any number of agents, parallel
   subagents, and multi-agent workflows may work in this project concurrently
   (still coordinate builds per rule 4 so only one `cargo` command runs at a
   time on this 15 GB machine). Before relaunching a stalled agent, check that
   it is truly active (file mtimes, running processes); after a crash or
   restart launch a fresh agent with explicit state instead of resuming it.
   Tasks cut off when an agent stops are not dropped: relaunch them and finish
   them before starting new work.
3. **Stay inside the project.** Never touch anything outside the project
   directory (no `~/.cache`). Exception, standing permission from the user
   (2026-11-03): `~/.ollama` and `~/.lmstudio` may be used by the Ollama and LM
   Studio runs (export commands, `verify_runtimes.sh`, Samples); touch only the
   models Ferrum itself creates there and remove only those. Scratch files go
   in the session scratchpad.
4. **Low-memory machine (15 GB).** Build with
   `CARGO_BUILD_JOBS=3 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`,
   run one cargo command at a time, and do not run `llvm-cov` together with
   tests.
5. **Tests run after every added feature**, the whole suite, not just the new
   tests. Report the exact pass/fail/ignored counts; fix or disclose any failure.
6. **No invented output.** Every number and command output in the docs comes
   from a real run on this machine. Say plainly what was not run.
7. **Push after every green suite, merge when a feature is done.** After each
   full-suite run with no failures, push the branch (or `main`); push at
   least once a day. As soon as a feature is complete, fast-forward merge it to
   `main` and push. No PRs, no merge commits. "Finish completely" also means
   resolving the remaining Minor review findings in one polish commit first.
8. **`ferrum_gui` is outside the workspace.** Build and test it from its crate
   dir; use `node --check` for the UI JavaScript.
9. **Docs stay in sync with the code.** Update `STATUS.md` (snapshot, test
   counts, known issues, roadmap, section 7) in the feature's commit. Only the
   docs listed under Conventions exist (plus `docs/COVERAGE-RESULTS.md`, rule
   10, the tutorials of rule 14, and reports the user asks for by name:
   `docs/FERRUM-CAPABILITIES.md`, `docs/GAP-REPORT.md`, `docs/AUDIT-REPORT.md`, `docs/gpt2-vs-llama-qwen.md`
   (asked for on 2026-11-05)); add no others.
10. **Coverage is measured by CI on every push; no local runs.** The CI
    `coverage` job runs on every push as the gate (user decision, 2026-11-04:
    the daily noon run of `scripts/coverage.sh` is dropped). Do not run
    `scripts/coverage.sh` locally on a schedule or on demand; a local run is
    for the user to ask for by name. Find gaps by reasoning from the last
    results in `docs/COVERAGE-RESULTS.md` and the unit tests, and read raised
    floors from a real CI coverage job log. Past local runs stay recorded in
    `docs/COVERAGE-RESULTS.md` (no run on 2026-11-02, by the user's
    instruction; the last local run was the noon run of 2026-11-03).
11. **Run the tests and fix every failure before every commit.** The full
    `cargo test --workspace --release` (plus clippy and fmt) is green before a
    commit is made; a red or untested tree is never committed.

12. **Clean engineering.** Modular code with high cohesion and low coupling:
    one concern per module, a small public surface, dependencies pointing one
    way.
13. **Tests by tier.** Every new feature lands with a unit test. When a
    functionality is complete, add functional tests for it; when a module is
    complete, add integration tests for the module. New tests use stubs or
    fakes instead of full or tiny trained models, so the suite stays fast.
14. **Docs with tutorials.** When a new functionality is complete, document it
    with a tutorial in the `docs/` folder. This supersedes the "add no other
    docs" limit in rule 9 and Conventions for tutorials placed in `docs/`.

15. **Coverage floor.** The CI coverage floors stay in the 95 %+ range and are
    raised toward 100 % as measured runs allow; reach 100 % wherever possible.
    A floor is only raised to a value a real run has met. (`CLAUDE.md` and `GEMINI.md` are
    symlinks to `AGENTS.md`.)

16. **Ask only when there is no clear choice.** When a question has a
    **Recommended** option, take it without asking. Ask the user only when no
    option is marked Recommended, or when the choice is genuinely ambiguous or
    confusing. Never fill a real gap with an unstated assumption: if you took a
    Recommended option or ruled on a detail, say so in one line. Subagents
    report real doubts back (NEEDS_CONTEXT) and the controller relays them
    only under this same test. (This replaces the earlier "ask, never assume"
    rule of 2026-11-03; `CLAUDE.md` and `GEMINI.md` are symlinks to `AGENTS.md`,
    so the rule applies to all three.)

17. **Hand-off file, and the 98 % trigger.** After every agent result (and at
    every task boundary) refresh `.superpowers/HANDOFF.md` (git-ignored): the
    goal, what is done and pushed, the running or paused agents, uncommitted
    files, the next steps in order, every open question for the user, and which
    brief a fresh agent needs if the running one dies. At every task boundary,
    before dispatching the next agent, read the real 5-hour usage: first
    `.superpowers/usage.json` (`five_hour_used_percentage`; ignore it when
    `written_at` is more than 10 minutes old), else the percentage the user
    reports from the status line (`5h:N%`). A model cannot see the status line
    or the limit itself, so `.claude/settings.json` runs
    `scripts/statusline.sh` as the status line: it records the 5-hour usage in
    `usage.json` and the context-window usage in `context.json`, then hands the
    JSON to the user's own `~/.claude/statusline-command.sh` so the display is
    unchanged. `scripts/handoff_check.sh` runs as a `PostToolUse` and
    `UserPromptSubmit` hook: the first time either figure reaches 98 %
    (`HANDOFF_AT` overrides) it injects the hand-off instruction, then stays
    quiet until both fall under 90 %. If that message appears, obey it before
    anything else. Both scripts are tested in
    `tests/tests/test_context_scripts/`. At **98 % or more**: do not dispatch another agent,
    rewrite `.superpowers/HANDOFF.md` completely (the file is the only thing the
    next session gets), commit and push finished work, say so in one line, and
    stop. At the start of every session, if `.superpowers/HANDOFF.md` exists,
    read it first, continue from its next steps, and mark it consumed. When the
    limit kills a running agent, never resume it: launch a fresh one with
    explicit state (rule 2).

18. **The default branch is `main`, never `master`.** The repository's default
    branch was renamed from `master` to `main` on 2026-11-03. Use `main` for
    every merge, push, checkout, diff base and CI/release reference; do not
    recreate or mention `master` as the integration branch in new work.

19. **Every added file gets unit tests.** When a source file is added (Rust
    module, JS module, script), the same commit adds unit tests that cover its
    functionality, in the file's own `#[cfg(test)]` module or `tests.rs`, or in
    the matching `*.test.js`. This is per file, on top of rule 13's tiers; a
    file with nothing testable (a pure re-export `mod.rs`) says so in the commit
    message.

20. **Keep the repo modular and fully tested.** Extends rules 12, 13 and 19.
    Each file has one cohesive purpose; split a file that mixes concerns. Keep
    coupling low: modules talk through small public interfaces, dependencies
    point one way, no cycles, no reaching into another module's internals.
    Follow good engineering practice (DRY, small functions, clear names,
    errors handled not swallowed). Test at every tier that applies: unit tests
    per file; functional tests per feature; integration tests per module and
    across crates; a regression test with every bug fix, which fails without
    the fix; and determinism, property, golden or end-to-end tests where the
    behaviour calls for them. Say in the commit message which tiers a change
    added and why any tier was skipped.

21. **Unlimited agents (2026-12-24).** There is no cap on the number of
    agents working in this project; the main session may spawn parallel
    subagents, helpers, and multi-agent workflows freely (superseding the
    "Use only one agent" rule of 2026-11-30 and the earlier "one coordinator
    and one helper" rule of 2026-11-07). Coordinate heavy builds per rule 4.

22. **Template vs project rules (user decisions, 2026-11-30).** Where the
    template sections 1 to 7 at the top of this file clash with the project
    rules, these rulings apply:
    - **100-line limit: ratchet.** No source or test file may exceed 100
      lines. The repo-wide test `test_line_limit` enforces it with an
      allowlist of the files that were over the limit on 2026-11-30, each
      with its current length as a ceiling. A listed file may shrink but never
      grow; a new file over 100 lines fails. Split the listed files batch by
      batch, each batch suite-green, and remove them from the allowlist as
      they come under the limit.
    - **Coverage: project rules win.** Coverage runs only in CI (rule 10);
      the floors stay at 95 %+ and rise toward 100 % (rule 15). The template's
      local 100 % gate before every commit does not apply.
    - **Docs: the template wins.** Docs use lowercase kebab-case names
      (`readme.md`, `manual.md`, `status.md`, `samples.md`, `glossary.md`,
      `metrics.md`), the template's reports exist (`test-time-report.md`,
      `system-profile.md`, `next-steps.md`), and every doc page carries one
      colored Mermaid diagram per 200 words. This overrides the fixed doc set
      of rule 9 and Conventions, which still forbid docs beyond these, the
      named reports and the tutorials.
    - **License: SSPL dual license** (user decision 2026-11-30). `LICENSE`
      (SSPL v1.0 or a commercial license) and `LICENSE-SSPL.txt` govern; the
      Cargo `license` fields are `SSPL-1.0`. Section 5 above is updated.
    - **Data-only source files count.** A `.rs`/`.js`/`.sh`/`.py` file is
      under the 100-line limit even when it holds only data (help texts,
      fixtures); only non-code formats (Markdown, JSON, HTML, CSS, TOML) are
      exempt.
    - **Splits move their tests along.** A file split for the limit takes the
      existing tests of the code it receives (in its own `tests.rs`); rule 19
      asks for a new test only where a piece is left with none.
    - **Split commits come in batches.** One suite-green commit per batch of
      mechanical splits, one per large file split by concern (rule 1 allows
      it for this refactor).
    - **Push: rule 7 is standing permission.** Pushing the branch or `main`
      after a green suite, as rule 7 says, needs no per-push confirmation in
      this repo. Force-push stays forbidden.

23. **Descriptive file names (2026-12-24).** Name every new or split file
    after what it contains (e.g., `sampling.rs`, `validation.rs`, `dims.rs`),
    never generic placeholders like `part_a.rs`, `part_b.rs`, `part_1.rs`, or
    `part_2.rs`.

## Hard constraints

Do not break these; they are the product's selling points.

- **GGUF only.** Every file Ferrum writes — models, training checkpoints,
  tokenizer files — is GGUF v3. FINF is removed; do not reintroduce a custom
  binary format. Ferrum's own BPE SLMs are `general.architecture = "gpt2"` and
  must keep running in llama.cpp (the runtime compatibility test guards this).
  Checkpoints are `ferrum-checkpoint`, tokenizer files `ferrum-tokenizer`,
  pre-tokenized corpora (`tokenize`; I16/I32 `tokens` tensor streamed by
  `Read`+`Seek`) `ferrum-tokens`. A new file Ferrum writes is a new GGUF kind,
  never a custom binary format.
  Non-transformer models (tabular MLPs, character-level SLMs) use the generic
  `ferrum` layout and do not run in llama.cpp.
- **`ferrum_core` has two external dependencies**, both pure-Rust Unicode tables:
  `unicode-general-category` (the GPT-2 pre-tokenizer's `\p{L}`/`\p{N}`) and
  `unicode-normalization` (NFKC for `prepare`). Add no others — std only; its
  threading and matmul kernels are hand-written. Benchmarks are std-only too
  (`harness = false`, no Criterion). The other crates pull their own
  (`slm_cli`: sha2/serde_json/ctrlc; `slm_server`: axum/tokio/serde/serde_json/sha2;
  `slm_wasm`: wasm-bindgen; `ferrum_gui`: Tauri and a few helpers, see its `Cargo.toml`). A new dependency anywhere
  needs a benchmark that shows a gain (or that it replaces more code than it
  adds), a passing determinism test, a working `wasm32-unknown-unknown` build of
  `ferrum_core`, and `cargo deny check`. `rayon`, `ndarray`, and `faer` were
  measured and not adopted (`MANUAL.md` §2.2.1).
- **`#![forbid(unsafe_code)]`** in every crate root, including examples,
  benches, and build scripts. A repo-wide test (`test_no_unsafe`) scans for
  `unsafe`. No SIMD intrinsics. Never call a dependency's `unsafe fn` directly.
- **Deterministic at any thread count, on one platform.** Matmuls split across
  the persistent worker pool in `parallel.rs`; results must stay bit-for-bit
  identical regardless of `FERRUM_NUM_THREADS`, and generation and evaluation
  are identical at any thread count. The one exception is the data-parallel
  trainer: `train --threads 0` (auto) takes its shard count from
  `FERRUM_NUM_THREADS` or the core count, and a different shard count changes
  the trained weights. Training is reproducible for a fixed `--threads`, and
  the DVC pipeline pins it (`train.threads` in `params.yaml`). That is a
  per-platform guarantee: CI found the f32 bits recorded on Linux (x86_64 and
  aarch64 agree) did not match on macOS and Windows, so bit-identity across
  operating systems is NOT claimed, and `dvc.lock` hashes were recorded on
  Linux x86_64. `cargo test -p slm_cli --release --test determinism` enforces
  the thread-count part.
- **Platforms.** Linux x86_64 is the gated platform (every CI job). Linux
  aarch64, macOS (Apple silicon), Windows and Windows-on-Arm run only the
  `portable` job (build + test, not a required gate; green on all four runners
  in CI run 41691008924 after two red runs that found real bugs, see
  `STATUS.md` §5 and §7.0.13). Some behaviour is Linux-only: the
  RAM guard reads `/proc/meminfo`, and the Linux-recorded bit goldens do not
  hold elsewhere. Do not claim a platform works until its CI job is green, and nothing has run on physical macOS, Windows or Snapdragon hardware.
- **WASM-portable.** `ferrum_core` and `slm_wasm` must compile and run for
  `wasm32-unknown-unknown` (no threads/fs assumptions on that path). CI builds
  `slm_wasm` for wasm32.
- **Backward compatibility.** `TransformerConfig` is extended with new fields +
  `Default`; callers use `..TransformerConfig::default()`. The positional
  `train_transformer*` functions keep stride 1 and their exact results. Record
  any compat change in `STATUS.md` §7. FINF files do not load (deliberate).
- **Tests first.** Every feature lands with its unit tests in the same commit
  (Working rules 1 and 5).
- **Scoring semantics.** `evaluate()` and `--val` use `score_rolling`, which
  scores every token. `temperature == 0` is exact argmax. `<|endoftext|>` is
  always a reserved special token.

## Layout

| Path | What |
|---|---|
| `ferrum_core/` | The engine library; everything calls into it. The large modules are directories (`slm/`, `train_transformer/`, `loader/`, `gguf/`, `gguf_write/`, `llm_train/`, `layer/`, `tokenizer/`): `mod.rs` re-exports the public API, submodules hold one concern each with its own tests, shared fixtures live in a `#[cfg(test)] test_support.rs`. `token_file/` (the `ferrum-tokens` writer and streaming reader) is a small directory too. `dataset` (cleaning), `ckpt`, `meta`, `ops`, `parallel`, `quant` and `llm` are single files. `examples/library_tour.rs` is the program behind `SAMPLES.md` §10. |
| `slm_cli/` | Binary `train_transformer`: train, run, generate, eval, info, prepare, tokenize, run-gguf, eval-gguf, finetune-gguf, export-gguf, export-ollama, export-lmstudio. It is also a library (`src/lib.rs`: `slm_cli::prepare`, the prepare pipeline with progress and cancel, `slm_cli::runtime_export`, the Ollama / LM Studio export, and `slm_cli::tokenize` / `token_corpus`, the token-file writer and opener) that `ferrum_gui` depends on by path, so front ends share the logic instead of copying it (it lives here, not in `ferrum_core`, because it needs `sha2`/`serde_json`). `tests/tokenize_cli.rs` and `tests/token_train_cli.rs` cover token files; `tests/tiny_e2e.rs` and `tests/tiny_gguf_e2e.rs` drive the BPE pipeline and the imported-GGUF fine-tune/export path end to end through the real binary with tiny models |
| `slm_server/` | Binary `ferrum-serve` (axum): `/health`, `/v1/info`, `/v1/loglikelihood`, `/v1/loglikelihood_rolling`, `/v1/generate`, for Ferrum models and imported `llama`/`qwen2` GGUFs (`load.rs` picks the kind by `general.architecture` and runs the RAM guard, `backend.rs` dispatches, `imported.rs` holds the `LlamaModel` path). It is also a library: `bind` (exposure guard, model load, socket bind; real address, startup banner, request counter and log) then `Bound::serve`, which the binary and `ferrum_gui`'s Serve tab share. `tests/tiny_http_e2e/` serves a tiny model from the real binary, `tests/imported_e2e.rs` a synthetic tiny llama (and SmolLM2-135M when `.ferrum-dev/models/` has it) |
| `slm_wasm/` | wasm-bindgen browser bindings (`Slm` text API, `TransformerSLMModel` token-id model); native-callable logic in `text.rs` and `token_model.rs` (`lib.rs` is one-line forwards, excluded from coverage), unit tests compare it with the library; `demo/` is the browser demo page + Web Worker with dependency-free Node tests (`node slm_wasm/demo/*.test.js`); `tests/node.rs` is the `wasm-bindgen-test` suite (wasm32 only, runs on CI) |
| `eval/lighteval/` | Python: `FerrumModel`, `ferrum_tasks.py`, `run.sh`; pinned `lighteval==0.13.0` |
| `dvc.yaml`, `params.yaml`, `dvc.lock`, `.dvc/` | fetch → prepare → train → eval (the `lighteval` stage is opt-in in `eval/lighteval/dvc.yaml`) |
| `scripts/` | `fetch.sh`, `bench_slm.sh`, `build_wasm.sh`, `verify_runtimes.sh`, `coverage.sh` (local line coverage, only when the user asks, rule 10), `statusline.sh` and `handoff_check.sh` (the rule 17 trigger) |
| `tests/` | Cross-crate integration/regression tests (`tests/tests/*.rs`), incl. `test_context_scripts/` (the rule 17 scripts), `test_runtime_compat.rs` and `test_tiny_library.rs` (tiny-model library end to end) `test_bench_script.rs` (`scripts/bench_slm.sh` path handling) and `test_cli_matrix/` (every subcommand has a binary test, every server route an HTTP e2e test) |
| `docs/` | `FERRUM-CAPABILITIES.md` (capability estimates by RAM tier and processor), `gpt2-vs-llama-qwen.md` (GPT-2 vs Llama vs Qwen comparison tables and the case for GPT-2 on CPU and GPU), `GAP-REPORT.md` (functionality gaps and the front-end parity matrix), `RESUME-CANCEL-AND-PREPARE.md` (tutorial: exact resume, corpus identity, cancel, the prepare commit marker), `SERVING-IMPORTED-MODELS.md` (tutorial: serving an imported Llama/Qwen GGUF with `ferrum-serve`), `SLM-EDGE-USE-CASES.md` (a standalone article on what small language models do on edge devices; it makes no claims about Ferrum), `AUDIT-REPORT.md` (the 2026-11-05 audit: method, findings, what passed and what was not run), `GUI-TOOLTIPS.md` (the GUI tooltip texts and their guard), `COVERAGE-RESULTS.md` (the record of past local coverage runs), plus the agent-skill config in `docs/agents/` and the plans/specs in `docs/superpowers/` |
| `ferrum_gui/` | Tauri app "Ferrum SLM Studio" — **excluded from the workspace**. `src/` is grouped by concern: `commands/` (the Tauri commands per tab), `sizing/` (hardware, estimates, pre-flight, Capable), `data/` (datasets, prepare, tokenize), `serving/` (serve, runtime_export), `infra/` (error, http, jobs, paths, progress); dependencies point `commands` -> `sizing`/`data`/`serving` -> `infra`, and code names the group (`crate::infra::error`); `lib.rs` re-exports only the public `estimate`, `estimate_cmd` and `hardware` as `ferrum_gui_lib::x`; `ui/` holds `index.html`, `styles.css`, `logo.png` and the folders `core/`, `tabs/`, `tests/` (see Commands); `src/serving/serve.rs` runs the `slm_server` library in-process for the Serve tab; `docs/assets/logo.png` is the source of every bundle icon (`cargo tauri icon docs/assets/logo.png -o <dir>`; `icons/icon.svg` was removed 2026-11-07; `ui/favicon.ico` and `docs/assets/favicon.png` are the favicon); `.github/workflows/release.yml` builds the Linux AppImage and deb (tags `v*` and `workflow_dispatch`, draft release on a tag) |

This repo's directory is `ferrum-cpu` inside the workspace folder `ferrum`
(`/home/thomas/Projects/ferrum/`; the GitHub repo is `ferrum-cpu`).
Sibling folders `../ferrum-ml` (tabular MLP demos, depends on `ferrum_core` by
path `../../ferrum-cpu/ferrum_core`; its models are GGUF), `../ferrum-junk`
(archive of removed features) and `../ferrum-gpu` (plan for a GPU edition, no
code yet: `../ferrum-gpu/PLAN.md`) are separate repos. Changing a `ferrum_core`
public API can break `ferrum-ml`.

## Two Transformer stacks — don't mix them up

They share only the low-level kernels (`ops`, `parallel`, `quant`).

| | Ferrum's own | Imported |
|---|---|---|
| Modules | `train_transformer`, `slm`, `tokenizer`, `meta`, `loader` | `gguf`, `gguf_tokenizer`, `llm`, `llm_train`, `gguf_write`, `chat_format` |
| Architecture | GPT-2: learned positions, LayerNorm, GELU MLP, dense MHA, no head bias | RoPE, RMSNorm, SwiGLU, GQA |
| Training | from scratch, Adam/AdamW, int8 QAT (= Q8_0) | AdamW fine-tuning (f32) |
| Ships as | `gpt2` GGUF (F32/Q8_0/Q4_0), tokenizer inside | GGUF v3 |

## Commands

Run from the repo root unless noted. This mirrors CI (`.github/workflows/ci.yml`), which also passes `--locked` to
cargo and checks the workspace on the MSRV (`rust-version = "1.87"`).

```bash
cargo build --workspace
cargo test --workspace --release          # CI runs it without --release
cargo test -p slm_cli --release --test determinism
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo build -p slm_wasm --target wasm32-unknown-unknown --release
cargo clippy -p slm_wasm --target wasm32-unknown-unknown -- -D warnings
cargo deny check
cargo bench --bench gemm                  # matmul/decode microbenchmark
scripts/coverage.sh [--rust|--gui|--js|--py|--all] [--fail-under N]   # line coverage -> target/coverage/; run alone, never beside cargo test (missing lines: missing.txt, gui-missing.txt)
scripts/bench_slm.sh data/prepared/train.txt   # train/eval/generate speed of the 507,552-param reference
bash scripts/build_wasm.sh                # slm_wasm → slm_wasm/pkg/ + demo/pkg/ (needs wasm-bindgen 0.2.122)
# optional, CI only unless you install wasm-bindgen-cli 0.2.122: the wasm module under Node
CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner cargo test -p slm_wasm --target wasm32-unknown-unknown --release --test node
```

On a 15 GB machine build with fewer jobs and no LTO:
`CARGO_BUILD_JOBS=3 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`.

Data, serving, and evaluation:

```bash
train_transformer prepare --input corpus.txt --out data/prepared --dedup --nfkc
cargo run --release -p slm_server -- --model models/slm.gguf      # ferrum-serve, 127.0.0.1:8080
python3 -m venv .venv && .venv/bin/pip install -r requirements-dataops.txt
.venv/bin/dvc repro && .venv/bin/dvc status
python3 -m unittest discover -s eval/lighteval -p 'test_*.py'    # CI runs this; skips what needs lighteval
eval/lighteval/run.sh --model models/slm.gguf --test data/prepared/test.txt --out metrics/lighteval.json --max-samples 200
```

Runtime compatibility tests skip a tool that is absent, unless
`FERRUM_REQUIRE_RUNTIMES=1` is set (then a missing tool fails the test; CI's
`runtimes` job sets it, with `FERRUM_SKIP_LMSTUDIO=1` as its one exemption).
`export-ollama`/`export-lmstudio` find their tool by flag (`--bin`), then env
(`FERRUM_OLLAMA`, `FERRUM_LMS`), then `PATH`, then the default install path;
the tests and `scripts/verify_runtimes.sh` find llama.cpp through
`FERRUM_LLAMA_BIN`. Export commands refuse non-gpt2 GGUFs (for a llama GGUF the Ollama route is a hand-written Modelfile, Manual §9.5). The LM
Studio check needs `FERRUM_VERIFY_RUNTIMES=1`. No test or CI job runs a real Ollama
(removed 2026-11-04 by user decision); `export-ollama` is tested with fake binaries and
`--modelfile-only` only.

```bash
FERRUM_REQUIRE_RUNTIMES=1 cargo test -p integration_tests --release --test test_runtime_compat -- --nocapture --test-threads 1
```

**`ferrum_gui`** is outside the workspace, so `cargo … -p ferrum_gui` from the
root fails. Work inside the crate:

```bash
cd ferrum_gui
cargo fmt -- --check && cargo clippy --all-targets -- -D warnings && cargo test
cargo tauri dev                           # run the app
cargo tauri build --bundles appimage,deb  # what .github/workflows/release.yml runs (it downloads linuxdeploy: CI only)
for f in $(find ui -name '*.js'); do node --check "$f" || exit 1; done && for t in ui/tests/*.test.js; do node "$t" || exit 1; done
```

After changing what `live.js` (its `live_params.js` and `live_estimate.js` parts) or a tab module (`*_tab.js` and its parts, e.g. `train_params.js`, `serve_form.js`) sends to the backend, refresh the pinned
arguments with `UPDATE_FIXTURE=1 node ui/tests/live.test.js` and
`UPDATE_FIXTURE=1 node ui/tests/app_flows.test.js`; `cargo test` then checks them against
the Rust types. `cargo test` also needs no display (Tauri's mock runtime).

The UI (`ui/index.html`, `ui/styles.css` and `ui/logo.png` at the top, where `frontendDist` points; `ui/core/` the shell, `app.js` and the shared scripts; `ui/tabs/` one `*_tab.js` module per tab; `ui/tests/` the Node tests, the stub-DOM helpers and both fixtures) is static — `cargo build`
won't catch JS errors; `node --check` is the gate. Tabs are generic: a
`<button class="tab" data-tab="X">` auto-wires to `<section class="panel" id="panel-X">`.

## Conventions

- Rust 2021, rustfmt defaults (`rustfmt.toml`, Unix newlines); clippy clean with `-D warnings`.
- New CLI flags go in the per-subcommand `*_FLAGS` tables in `slm_cli/src/args.rs`;
  the parser rejects anything not listed.
- Deliberate simplifications are marked with a `// ponytail:` comment naming the
  ceiling and the upgrade path.
- Docs are `README.md`, `MANUAL.md`, `STATUS.md`, `SAMPLES.md`, and
  `GLOSSARY.md`, plus the article `docs/SLM-EDGE-USE-CASES.md`. Don't add other top-level docs; update `STATUS.md` (snapshot,
  test counts, known issues, roadmap, §7 compatibility) when shipping a
  feature. Every command in `SAMPLES.md` is executed and its output pasted from
  the run; no invented numbers. `GLOSSARY.md` is a beginner-facing guide to LLM
  terms, not a domain glossary for agents.
- Git: solo repo, linear history; see Working rules 1 and 7. Each commit builds
  and passes its tests on its own. Conventional-style subjects
  (`feat(gguf): …`, `fix(gui): …`, `docs(status): …`).

## Agent skills

### Issue tracker

GitHub Issues via the `gh` CLI; external PRs are not a triage surface. See `docs/agents/ISSUE-TRACKER.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/TRIAGE-LABELS.md`.

### Domain docs

Single-context: one `CONTEXT.md` + `docs/adr/` at the repo root (created lazily). See `docs/agents/DOMAIN.md`.
