#!/usr/bin/env bash
# Status-line wrapper for AGENTS.md rule 17 (the 98 % trigger). Claude Code pipes a JSON document
# (cwd, context window, rate limits) to the status-line command; a model cannot see the status
# line, so this records the real figures for scripts/handoff_check.sh:
#   <project>/.superpowers/usage.json    {five_hour_used_percentage, written_at}
#   <project>/.superpowers/context.json  {context_used_percentage, written_at}
# then hands the same JSON to the user's own status-line script so the display is unchanged.
#
#   FERRUM_STATUSLINE_DELEGATE   script to run for the display (default ~/.claude/statusline-command.sh)
#
# Requires jq. Never fails: a status line must not break the UI.
set -u
input=$(cat)
q() { printf '%s' "$input" | jq -r "$1" 2>/dev/null || true; }

dir=$(q '.workspace.project_dir // .cwd // empty')
# In a git worktree the project dir and the working dir differ; record in both.
cwd=$(q '.cwd // empty')
used=$(q '.context_window as $c
    | if $c.used_percentage != null then $c.used_percentage
      elif $c.remaining_percentage != null then 100 - $c.remaining_percentage
      else empty end')
five=$(q '.rate_limits.five_hour.used_percentage // empty')
num='^[0-9]+([.][0-9]+)?$'

record() { # file key value
    for target in "$dir" "$cwd"; do
        [ -n "$target" ] || continue
        mkdir -p "$target/.superpowers" 2>/dev/null &&
            jq -n --arg k "$2" --argjson v "$3" --arg t "$(date +%s)" \
                '{($k): $v, written_at: ($t | tonumber)}' \
                >"$target/.superpowers/$1.tmp" 2>/dev/null &&
            mv "$target/.superpowers/$1.tmp" "$target/.superpowers/$1" 2>/dev/null
    done
}
[[ "$used" =~ $num ]] && record context.json context_used_percentage "$used"
[[ "$five" =~ $num ]] && record usage.json five_hour_used_percentage "$five"

delegate=${FERRUM_STATUSLINE_DELEGATE:-$HOME/.claude/statusline-command.sh}
if [ -f "$delegate" ]; then
    printf '%s' "$input" | bash "$delegate"
else
    printf 'ctx %s%% 5h %s%%' "${used:-?}" "${five:-?}"
fi
exit 0
