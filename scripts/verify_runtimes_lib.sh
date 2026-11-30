# Helpers for verify_runtimes.sh (sourced, never run alone). They read the main script's
# globals (require, failed, model, prompt, n, llama_dir, tmp) when called.
say()  { echo "verify_runtimes: $*"; }
fail() { say "FAIL $*"; failed=1; }
# $1 = what is missing. Skip, or fail when runtimes are required.
missing() { if [ "$require" = 1 ]; then fail "$1 not found (FERRUM_REQUIRE_RUNTIMES=1)"; else say "SKIP $1 not found"; fi; }

command -v python3 >/dev/null || { echo "python3 is required (JSON parsing)" >&2; exit 2; }
# json_field <key>: first string value of <key> in the JSON on stdin ("" if absent).
json_field() { python3 -c 'import json,sys
d=json.load(sys.stdin)
def find(o,k):
    if isinstance(o,dict):
        if k in o: return o[k]
        for v in o.values():
            r=find(v,k)
            if r is not None: return r
    elif isinstance(o,list):
        for v in o:
            r=find(v,k)
            if r is not None: return r
print(find(d,sys.argv[1]) or "",end="")' "$1"; }
answers() { (exec 3<>"/dev/tcp/${1%:*}/${1##*:}") 2>/dev/null; }
# trimmed: strip trailing whitespace/newlines (llama-completion appends some).
trimmed() { local s=$1; printf '%s' "${s%"${s##*[![:space:]]}"}"; }


# reference <tokens>: greedy continuation of the prompt (prompt echo removed), run a few times
# because llama.cpp's async logger can drop the tail of a tiny model's output.
reference() {
  local best="" out i
  for i in 1 2 3; do
    out=$("$llama_dir/llama-completion" -m "$model" -p "$prompt" -n "$1" --temp 0 -no-cnv --no-warmup </dev/null 2>/dev/null)
    out=${out#"$prompt"}
    [ "${#out}" -gt "${#best}" ] && best=$out
  done
  trimmed "${best//\[end of text\]/}"
}

# same <got> <want...>: got equals one of the candidates (after trimming).
same() { local g w; g=$(trimmed "$1"); shift; for w in "$@"; do [ "$g" = "$(trimmed "$w")" ] && return 0; done; return 1; }
