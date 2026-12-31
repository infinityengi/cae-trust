#!/usr/bin/env bash
# CLAIX array job, one case per element (written on the laptop, untested on CLAIX).
# Caller sets NAMES_FILE, DATA (case dir root), OUT, CAETRUST_SIF_DIR, CAETRUST_SCRATCH;
# pass the account with -A and --array=0-N on the submit command.
#SBATCH --job-name=caetrust-resolve
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
set -euo pipefail
: "${CAETRUST_SIF_DIR:?set CAETRUST_SIF_DIR (directory holding the .sif)}"
: "${CAETRUST_SCRATCH:?set CAETRUST_SCRATCH (scratch directory)}"
: "${NAMES_FILE:?set NAMES_FILE}"
: "${DATA:?set DATA}"
: "${OUT:?set OUT}"
: "${SLURM_ARRAY_TASK_ID:?run as a Slurm array job}"
export CAETRUST_CONTAINER_ENGINE=apptainer
export CAETRUST_SIF_DIR CAETRUST_SCRATCH
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$NAMES_FILE")
if [ -z "$NAME" ]; then echo "no case on line $((SLURM_ARRAY_TASK_ID + 1)) of $NAMES_FILE" >&2; exit 1; fi
mkdir -p "$OUT/$NAME"
uv run python -m caetrust.solvers.openfoam resolve --data "$DATA" --names "$NAME" \
  --out "$OUT/$NAME" --budget-min 230 --timeout-min 200 --summary "$OUT/$NAME/summary.json"
