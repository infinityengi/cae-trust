#!/usr/bin/env bash
# commit-msg hook: reject AI attribution trailers from any agent CLI (Claude Code, Copilot, agy).
set -euo pipefail
msg_file="$1"
if grep -qiE '^(co-authored-by:.*(claude|copilot|anthropic|openai|gemini|antigravity|noreply@github\.com|bot)|.*generated (with|by) .*(claude|copilot|gemini|ai))' "$msg_file"; then
  echo "commit rejected: AI attribution trailer found (repo policy: no AI co-author or 'Generated with' lines)." >&2
  grep -niE 'co-authored-by|generated (with|by)' "$msg_file" >&2 || true
  exit 1
fi
