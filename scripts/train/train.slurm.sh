#!/usr/bin/env bash
# One link of a resumable training chain for one ensemble member (written on the laptop,
# first run on CLAIX with a smoke test). Pass the account on the submit command: sbatch -A <project> ...
# Required environment: CAETRUST_CACHE, CAETRUST_CKPT, MEMBER, EPOCHS (optional: SEED).
#SBATCH --job-name=caetrust-train
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail

: "${CAETRUST_CACHE:?CAETRUST_CACHE is not set: directory with the AirfRANS cache (cache.json)}"
: "${CAETRUST_CKPT:?CAETRUST_CKPT is not set: parent directory for member_<N> checkpoints}"
: "${MEMBER:?MEMBER is not set: ensemble member index, for example 0}"
: "${EPOCHS:?EPOCHS is not set: total epoch target, for example 398}"

SEED="${SEED:-$MEMBER}"
CKPT_DIR="$CAETRUST_CKPT/member_$MEMBER"
mkdir -p "$CKPT_DIR"

if [ -f "$CKPT_DIR/SUMMARY.json" ]; then
    echo "member $MEMBER already finished (SUMMARY.json exists)"
    exit 0
fi

# Hydra keys are top level (cache_dir, not train.cache_dir). Training cases = the cases the cache was built for. train_member resumes from last.pt.
NAMES="$(python3 -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["names"]))' \
    "$CAETRUST_CACHE/cache.json")"

exec uv run python -m caetrust.train.airfrans_train \
    "cache_dir=$CAETRUST_CACHE" \
    "ckpt_dir=$CKPT_DIR" \
    "seed=$SEED" \
    "epochs=$EPOCHS" \
    "names_train=[$NAMES]"
