#!/usr/bin/env bash
# Pack OUT/<name>/results.jsonl for every case into OUT/results.tar (a few KB, easy to copy back).
# usage: pack-results.sh OUT      Fails when a case has no results.jsonl with a status ok row.
set -euo pipefail
if [ "$#" -ne 1 ]; then echo "usage: pack-results.sh OUT" >&2; exit 2; fi
OUT=$(realpath "$1")
LIST=$(mktemp)
trap 'rm -f "$LIST"' EXIT
for d in "$OUT"/*/; do
  [ -d "$d" ] || continue
  name=$(basename "$d")
  f="$d/results.jsonl"
  if ! grep -q '"status": *"ok"' "$f" 2>/dev/null; then
    echo "no ok row in $f" >&2
    exit 1
  fi
  echo "$name/results.jsonl" >> "$LIST"
done
if [ ! -s "$LIST" ]; then echo "no case folders in $OUT" >&2; exit 1; fi
tar -C "$OUT" -cf "$OUT/results.tar" -T "$LIST"
echo "wrote $OUT/results.tar ($(wc -l < "$LIST") cases)"
