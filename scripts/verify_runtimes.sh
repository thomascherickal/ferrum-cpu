#!/usr/bin/env bash
# Check that a Ferrum GGUF runs in llama.cpp and LM Studio and that both produce the same
# greedy continuation. Ollama is not checked (removed 2026-11-04 by user decision, Status.md §7).
#
#   scripts/verify_runtimes.sh <model.gguf>
#
# Tool discovery (each: env var, then PATH, then the default location):
#   llama.cpp  FERRUM_LLAMA_BIN (dir holding llama-completion), ~/.local/opt/llama.cpp-b11521
#   LM Studio  FERRUM_LMS (the `lms` binary),                    ~/.lmstudio/bin/lms
#
# A tool that is not found is skipped with a message, unless FERRUM_REQUIRE_RUNTIMES=1, which
# makes it a failure. FERRUM_SKIP_LMSTUDIO=1 skips LM Studio even then (CI has no desktop
# app; local pre-release runs must not set it). llama.cpp is the reference, so it is always
# needed. Exit status: 0 = every checked runtime matched llama.cpp, 1 = mismatch/missing
# required tool, 2 = usage.
#
# Env knobs: FERRUM_VERIFY_PROMPT (default "The cat sat"), FERRUM_VERIFY_N (default 16).
set -u
LC_ALL=C

model=${1:-}
[ -f "$model" ] || { echo "usage: $0 <model.gguf>" >&2; exit 2; }
model=$(realpath "$model")
prompt=${FERRUM_VERIFY_PROMPT:-The cat sat}
n=${FERRUM_VERIFY_N:-16}
require=${FERRUM_REQUIRE_RUNTIMES:-0}
failed=0
tmp=$(mktemp -d)
cleanup_repo="" cleanup_lms_id="" cleanup_lms_server=0
cleanup() {
  [ "$cleanup_lms_server" = 1 ] && "$lms" server stop >/dev/null 2>&1 || true
  [ -n "$cleanup_lms_id" ] && "$lms" unload "$cleanup_lms_id" >/dev/null 2>&1 || true
  [ -n "$cleanup_repo" ] && { rm -rf "$HOME/.lmstudio/models/$cleanup_repo" >/dev/null 2>&1 || true; rmdir "$HOME/.lmstudio/models/ferrum-test" >/dev/null 2>&1 || true; }
  rm -rf "$tmp"
}
trap cleanup EXIT
. "$(dirname "${BASH_SOURCE[0]}")/verify_runtimes_lib.sh"

# ---- llama.cpp (the reference) ----
llama_dir=""
for d in "${FERRUM_LLAMA_BIN:-}" "$(dirname "$(command -v llama-completion 2>/dev/null || echo /nonexistent/x)")" "$HOME/.local/opt/llama.cpp-b11521"; do
  [ -n "$d" ] && [ -x "$d/llama-completion" ] && { llama_dir=$d; break; }
done
[ -n "$llama_dir" ] || { missing "llama.cpp (FERRUM_LLAMA_BIN / PATH / ~/.local/opt/llama.cpp-b11521)"; exit "$failed"; }
want=$(reference "$n")
if [ -z "$(trimmed "$want")" ]; then fail "llama.cpp generated nothing for $model"; exit 1; fi
say "llama.cpp: $(printf '%q' "$want")"

# ---- LM Studio ----
if [ "${FERRUM_SKIP_LMSTUDIO:-0}" = 1 ]; then
  say "SKIP lm-studio (FERRUM_SKIP_LMSTUDIO=1)"
else
  lms=${FERRUM_LMS:-$(command -v lms 2>/dev/null || true)}
  [ -x "${lms:-/nonexistent}" ] || lms=$HOME/.lmstudio/bin/lms
  if [ -x "$lms" ]; then
    repo=ferrum-test/verify$$
    file=$(basename "$model")
    if answers 127.0.0.1:1234; then
      fail "port 1234 is already in use by a server this script did not start; stop it and rerun"
    else
      cleanup_repo=$repo
      if "$lms" import -y -l --user-repo "$repo" "$model" >"$tmp/import.log" 2>&1; then
        # The desktop app indexes new models asynchronously: poll the listing.
        key=""
        for _ in $(seq 30); do
          key=$("$lms" ls --json 2>/dev/null | python3 -c 'import json,sys
for m in json.load(sys.stdin):
    if m.get("path","").endswith(sys.argv[1]): print(m["modelKey"]); break' "$repo/$file")
          [ -n "$key" ] && break
          sleep 0.5
        done
        if [ -z "$key" ]; then
          fail "lms ls --json never listed $repo/$file"
        else
          id=ferrum-verify-$$
          cleanup_lms_id=$id
          if "$lms" load "$key" --gpu off --identifier "$id" -y >"$tmp/load.log" 2>&1 \
             && { cleanup_lms_server=1; "$lms" server start -p 1234 >"$tmp/server.log" 2>&1; }; then
            want1=$(reference $((n + 1)))
            body=$(python3 -c 'import json,sys; print(json.dumps({"model":sys.argv[1],"prompt":sys.argv[2],"max_tokens":int(sys.argv[3]),"temperature":0,"repeat_penalty":1.0}))' "$id" "$prompt" $((n + 1)))
            got=$(curl -s --max-time 15 --noproxy '*' -H 'Content-Type: application/json' http://127.0.0.1:1234/v1/completions -d "$body" | json_field text)
            say "lm-studio: $(printf '%q' "$got")"
            # LM Studio engines disagree on whether max_tokens counts the first token (n or n+1 visible).
            if [ -n "$(trimmed "$got")" ] && same "$got" "$want" "$want1"; then say "PASS lm-studio"; else fail "lm-studio output differs from llama.cpp"; fi
          else
            fail "lms load/server start failed: $(cat "$tmp/load.log" "$tmp/server.log" 2>/dev/null)"
          fi
        fi
      else
        fail "lms import failed: $(cat "$tmp/import.log")"
      fi
    fi
  else
    missing "lms (FERRUM_LMS / PATH / ~/.lmstudio/bin/lms)"
  fi
fi

[ "$failed" = 0 ] && say "OK" || say "FAILED"
exit "$failed"
