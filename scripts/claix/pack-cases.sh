#!/usr/bin/env bash
# Laptop: tar the case directories listed in NAMES_FILE (one per line). Read-only on the dataset.
set -euo pipefail
if [ "$#" -ne 1 ]; then echo "usage: pack-cases.sh NAMES_FILE" >&2; exit 2; fi
NAMES_FILE=$(realpath "$1")
cd "$(dirname "$0")/../.."
ROOT="$HOME/data/datasets/cae-trust/airfrans/Dataset"
OUT=.local/claix
mkdir -p "$OUT"
LIST=$(mktemp)
trap 'rm -f "$LIST"' EXIT
while IFS= read -r name; do
  [ -n "$name" ] || continue
  if [ ! -d "$ROOT/$name" ]; then echo "missing case: $name" >&2; exit 1; fi
  echo "$name" >> "$LIST"
done < "$NAMES_FILE"
tar -C "$ROOT" -cf "$OUT/cases.tar" -T "$LIST"
echo "wrote $OUT/cases.tar ($(wc -l < "$LIST") cases)"
