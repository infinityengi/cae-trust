# OpenFOAM checks on a Slurm cluster (RWTH CLAIX)

Four of the five AirfRANS check cases were solved this way. CLAIX has no Docker, so the image runs as an Apptainer `.sif` built from the same docker image.
The scripts hold no account, project id, user or host name: pass the account with `-A` on the submit command.

## Laptop
1. Write the names still pending (`mkdir -p .local/claix` first):
   `uv run python -m caetrust.solvers.openfoam pending --data ~/data/datasets/cae-trust/airfrans/Dataset --select acceptance --rows ~/data/datasets/cae-trust/airfrans/resolve/m3-r2/results.jsonl > .local/claix/names.txt`
2. `scripts/claix/export-image.sh` writes `.local/claix/caetrust-openfoam_dev.tar.gz` and `.source.json`.
3. `scripts/claix/pack-cases.sh .local/claix/names.txt` writes `.local/claix/cases.tar`.
4. Copy the repo, the tar.gz, the source.json, cases.tar and names.txt to CLAIX.

## CLAIX
5. In the repo run `uv sync`. Unpack the cases: `mkdir -p $WORK/cases && tar -C $WORK/cases -xf cases.tar`.
6. Build `caetrust-openfoam_dev.sif` in `$SIF_DIR` from the docker-archive tar.gz with Apptainer's
   `build` command (source `docker-archive:caetrust-openfoam_dev.tar.gz`; gunzip first if your
   version needs a plain tar). Keep `caetrust-openfoam_dev.source.json` next to the sif.
7. `export CAETRUST_SIF_DIR=$SIF_DIR CAETRUST_SCRATCH=$SCRATCH_DIR`.
8. Submit `scripts/claix/rehearse.slurm.sh` with `-A <your account>`. Check its log shows
   `REHEARSE OK` before the array.
9. Submit the array with `NAMES_FILE=names.txt DATA=$WORK/cases OUT=$WORK/out` exported,
   `--array=0-<N-1>` (N = lines in names.txt), `-A <your account>`, `scripts/claix/resolve.slurm.sh`.
   Each element solves one case with 16 MPI ranks, as on the laptop, so the recipe matches.

## Back on the laptop
10. Copy each `$OUT/<name>/results.jsonl` to
    `~/data/datasets/cae-trust/airfrans/resolve/m3-claix/<name>/results.jsonl`.
11. The merged results are in `results/airfrans-resolve.json`.
