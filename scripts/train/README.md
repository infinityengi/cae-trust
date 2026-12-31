# AirfRANS training launchers

The published networks were trained with `scripts/workstation/train_member.py`. These are the cluster and cloud
alternatives. Data and checkpoints never go in git.
Replace `<project>` with the CLAIX project id (passed on the command line, never stored here).

## 1. Download and cache on CLAIX (login node, resumable)

On the **login node**, under `$HPCWORK`:

```bash
cd $HPCWORK/cae-trust
uv run python -m caetrust.data.airfrans_manifest fetch --root $HPCWORK/airfrans   # resumable
uv run python -c "from pathlib import Path; from caetrust.data.airfrans_manifest import official_split; \
from caetrust.data.airfrans_tensors import write_cache; r=Path('$HPCWORK/airfrans'); \
write_cache(r, official_split(r,'full')[0], Path('$HPCWORK/airfrans_cache'))"
```

If the fetch is cut off, run it again; it continues. Check the zip sha256 against
`manifests/airfrans.json` before extracting.

## 2. Rehearsal

Do a CPU rehearsal of the same revision and configuration first.

## 3. Timing run

One member, 2 epochs, to measure seconds per epoch and size the chain:

```bash
export CAETRUST_CACHE=$HPCWORK/airfrans_cache CAETRUST_CKPT=$HPCWORK/ckpt_timing MEMBER=0 EPOCHS=2
sbatch -A <project> --export=ALL scripts/train/train.slurm.sh
```

Read `SUMMARY.json` (`epoch_seconds`) and compute links needed = ceil(EPOCHS x s/epoch / 12 h).

## 4. Five members as five Slurm chains

Each link is 12 h and resumes from `last.pt`. Chain links with `--dependency=afterany`
until `SUMMARY.json` exists (a finished member exits at once):

```bash
export CAETRUST_CACHE=$HPCWORK/airfrans_cache CAETRUST_CKPT=$HPCWORK/ckpt EPOCHS=398
for M in 0 1 2 3 4; do
  JID=$(MEMBER=$M sbatch -A <project> --parsable --export=ALL scripts/train/train.slurm.sh)
  for LINK in 2 3 4; do   # as many links as the timing run says
    JID=$(MEMBER=$M sbatch -A <project> --parsable --dependency=afterany:$JID --export=ALL scripts/train/train.slurm.sh)
  done
done
```

Done when `$HPCWORK/ckpt/member_N/SUMMARY.json` exists for N = 0..4.

## 5. Colab alternative

```bash
colab run --gpu A100 scripts/train/colab_run.py <repo-tarball-url-or-path> <member> <epochs>
colab download /content/ckpt/member_<member> ./member_<member>
```

The script installs the repo, fetches AirfRANS, verifies sha256, builds the cache, trains, saves
under `/content/ckpt` every epoch and prints `EPOCH n loss ...`. Colab VMs are not durable:
download after every session.

## 6. What to copy back

Copy `member_N/` (`SUMMARY.json`, `last.pt`, final checkpoint) to
`~/data/datasets/cae-trust/airfrans/train/member_N/` on the laptop. Not the cache, not the raw
dataset, not slurm logs. Check `SUMMARY.json` has `host` and `resources`.

## 7. Budget

Stop below 50 Colab units: check `colab usage` before every session.
