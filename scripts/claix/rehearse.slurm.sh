#!/usr/bin/env bash
# CLAIX (written on the laptop, untested on CLAIX). Pass the account with -A on the submit command.
#SBATCH --job-name=caetrust-rehearse
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
set -euo pipefail
: "${CAETRUST_SIF_DIR:?set CAETRUST_SIF_DIR (directory holding the .sif)}"
: "${CAETRUST_SCRATCH:?set CAETRUST_SCRATCH (scratch directory)}"
export CAETRUST_CONTAINER_ENGINE=apptainer
export CAETRUST_SIF_DIR CAETRUST_SCRATCH
uv run python -m caetrust.solvers.openfoam rehearse
