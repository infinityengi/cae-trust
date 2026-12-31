#!/usr/bin/env bash
# Workstation (Linux, container engine docker): re-solve the cases listed in NAMES_FILE one at a time.
# usage: run-cases.sh NAMES_FILE DATA OUT
#   DATA = directory holding one folder per case (made by fetch_cases.py), OUT = output root.
# Safe to re-run after an ssh drop, reboot or budget stop: resolve skips ok rows and re-solves error rows.
set -euo pipefail
if [ "$#" -ne 3 ]; then echo "usage: run-cases.sh NAMES_FILE DATA OUT" >&2; exit 2; fi
NAMES_FILE=$(realpath "$1")
DATA=$(realpath "$2")
mkdir -p "$3"
OUT=$(realpath "$3")
cd "$(dirname "$0")/../.."

# The dataset recipe is 16 MPI ranks per case; fewer cores would change the recipe, so stop and report.
if [ "$(nproc)" -lt 16 ]; then
  echo "STOP: nproc=$(nproc) < 16. The recipe needs 16 ranks; do not change it.." >&2
  exit 1
fi
unset CAETRUST_CONTAINER_ENGINE   # default engine is docker
IMAGE="${CAETRUST_OF_IMAGE:-caetrust-openfoam:dev}"
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "STOP: image $IMAGE missing. Run: bash scripts/docker-build.sh openfoam" >&2
  exit 1
fi
echo "image id: $(docker image inspect "$IMAGE" --format '{{.Id}}')"
uv run python -m caetrust.solvers.openfoam rehearse | tee "$OUT/rehearse.log"
grep -q "REHEARSE OK" "$OUT/rehearse.log" || { echo "STOP: rehearsal did not print REHEARSE OK" >&2; exit 1; }

failed=()
while IFS= read -r NAME; do
  [ -n "$NAME" ] || continue
  if [ ! -d "$DATA/$NAME" ]; then echo "missing case dir: $DATA/$NAME" >&2; failed+=("$NAME"); continue; fi
  mkdir -p "$OUT/$NAME"
  start=$(date +%s)
  uv run python -m caetrust.solvers.openfoam resolve --data "$DATA" --names "$NAME" \
    --out "$OUT/$NAME" --budget-min 600 --timeout-min 560 --summary "$OUT/$NAME/summary.json" || true
  echo "case $NAME: $(( $(date +%s) - start )) s wall"
  if ! grep -q '"status": *"ok"' "$OUT/$NAME/results.jsonl" 2>/dev/null; then failed+=("$NAME"); fi
done < "$NAMES_FILE"

if [ "${#failed[@]}" -gt 0 ]; then
  echo "NOT DONE (no ok row): ${failed[*]}. Run the same command again (it resumes)." >&2
  exit 1
fi
echo "ALL CASES OK. Next: bash scripts/workstation/pack-results.sh $OUT"
