# shellcheck shell=bash
# scripts/metrics/count.sh - sourced by scripts/update_metrics.sh. Part 1 of 5 of its
# Python program (count files and lines per language and per Rust crate); the parts print in order and run as one program.
metrics_py_count() {
  cat <<'PYEOF'
import os, subprocess, datetime, re

repo_root = os.getcwd()

# 1. Count commits
commit_count = subprocess.check_output(['git', 'rev-list', '--count', 'HEAD']).decode().strip()
latest_commit = subprocess.check_output(['git', 'log', '-1', '--format=%h (%cd)', '--date=short']).decode().strip()

# 2. Per-language LOC
langs = {
    'Rust (.rs)': ['.rs'],
    'Markdown (.md)': ['.md', '.MD'],
    'JavaScript (.js)': ['.js'],
    'JSON (.json)': ['.json'],
    'Python (.py)': ['.py'],
    'HTML (.html)': ['.html'],
    'YAML (.yml, .yaml)': ['.yml', '.yaml'],
    'Shell (.sh)': ['.sh'],
    'TOML (.toml)': ['.toml'],
    'CSS (.css)': ['.css'],
}

ext_map = {}
for lang, exts in langs.items():
    for ext in exts:
        ext_map[ext] = lang

stats = {lang: {'files': 0, 'lines': 0, 'blank': 0, 'comment': 0, 'code': 0} for lang in langs}
ignored_dirs = {'target', '.git', 'node_modules', '.gemini', '.claude', '.venv', '.venv-cov', 'samples'}

hash_comment_exts = {'.py', '.sh', '.yml', '.yaml', '.toml'}
c_comment_exts = {'.rs', '.js', '.css'}

for root, dirs, files in os.walk('.'):
    dirs[:] = [d for d in dirs if d not in ignored_dirs and not d.startswith('.venv')]
    for f in files:
        _, ext = os.path.splitext(f)
        if ext in ext_map:
            lang = ext_map[ext]
            path = os.path.join(root, f)
            try:
                with open(path, 'r', encoding='utf-8', errors='ignore') as fp:
                    lines = fp.readlines()
                stats[lang]['files'] += 1
                stats[lang]['lines'] += len(lines)
                is_hash = ext in hash_comment_exts
                is_c = ext in c_comment_exts
                for l in lines:
                    sl = l.strip()
                    if not sl:
                        stats[lang]['blank'] += 1
                    elif (is_c and (sl.startswith('//') or sl.startswith('/*') or sl.startswith('*'))) or (is_hash and sl.startswith('#')):
                        stats[lang]['comment'] += 1
                    else:
                        stats[lang]['code'] += 1
            except Exception:
                pass

# 3. Per-crate breakdown
crates = ['ferrum_core', 'slm_cli', 'slm_server', 'slm_wasm', 'ferrum_gui', 'tests']
crate_stats = {c: {'files': 0, 'lines': 0, 'code': 0, 'comment': 0, 'blank': 0} for c in crates}

for c in crates:
    for root, dirs, files in os.walk(c):
        dirs[:] = [d for d in dirs if d not in ['target', 'node_modules']]
        for f in files:
            if f.endswith('.rs'):
                path = os.path.join(root, f)
                try:
                    with open(path, 'r', encoding='utf-8', errors='ignore') as fp:
                        lines = fp.readlines()
                    crate_stats[c]['files'] += 1
                    crate_stats[c]['lines'] += len(lines)
                    for l in lines:
                        sl = l.strip()
                        if not sl:
                            crate_stats[c]['blank'] += 1
                        elif sl.startswith('//') or sl.startswith('/*') or sl.startswith('*'):
                            crate_stats[c]['comment'] += 1
                        else:
                            crate_stats[c]['code'] += 1
                except Exception:
                    pass

PYEOF
}
