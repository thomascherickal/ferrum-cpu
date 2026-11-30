#!/usr/bin/env bash
# Hook for AGENTS.md rule 17 (the 98 % trigger). Reads the figures scripts/statusline.sh recorded
# (5-hour usage and context window) and, the first time either reaches HANDOFF_AT percent
# (default 98), tells the agent to write .superpowers/HANDOFF.md and stop. It fires once per
# climb: the latch is cleared when the highest figure drops under 90 (a new window or compaction).
#
#   usage: handoff_check.sh [HookEventName]     (default PostToolUse; also UserPromptSubmit)
#   HANDOFF_AT        threshold in percent (default 98)
#   HANDOFF_MAX_AGE   ignore a figure older than this many seconds (default 600)
#
# Requires jq. Silent and successful whenever there is nothing to say.
set -u
event=${1:-PostToolUse}
threshold=${HANDOFF_AT:-98}
max_age=${HANDOFF_MAX_AGE:-600}
now=$(date +%s)
num='^[0-9]+([.][0-9]+)?$'

# The highest fresh figure among both files in the project dir and the current dir.
best=""
best_dir=""
for d in "${CLAUDE_PROJECT_DIR:-}" "$PWD"; do
    [ -n "$d" ] || continue
    for pair in usage.json:five_hour_used_percentage context.json:context_used_percentage; do
        f="$d/.superpowers/${pair%%:*}"
        [ -f "$f" ] || continue
        at=$(jq -r '.written_at // 0' "$f" 2>/dev/null || echo 0)
        [[ "$at" =~ ^[0-9]+$ ]] && [ $((now - at)) -le "$max_age" ] || continue
        v=$(jq -r ".${pair#*:} // empty" "$f" 2>/dev/null || true)
        [[ "$v" =~ $num ]] || continue
        if [ -z "$best" ] || awk -v a="$v" -v b="$best" 'BEGIN { exit !(a > b) }'; then
            best=$v
            best_dir="$d/.superpowers"
        fi
    done
done
[ -n "$best" ] || exit 0

flag="$best_dir/handoff-fired"
if awk -v u="$best" -v t="$threshold" 'BEGIN { exit !(u >= t) }'; then
    [ -s "$flag" ] && exit 0
    echo fired >"$flag"
    msg="USAGE AT ${best}% (AGENTS.md rule 17 threshold ${threshold}%). Do not start new work. Rewrite .superpowers/HANDOFF.md completely (goal, what is done and pushed, work in progress and its exact state, uncommitted files, next steps in order, open questions, what a fresh session needs to resume), commit and push finished work, say so in one line, then stop."
    jq -n --arg e "$event" --arg m "$msg" \
        '{hookSpecificOutput: {hookEventName: $e, additionalContext: $m}}'
elif awk -v u="$best" 'BEGIN { exit !(u < 90) }'; then
    : >"$flag" # an empty file is "not fired" (no rm: the command ban list)
fi
exit 0
