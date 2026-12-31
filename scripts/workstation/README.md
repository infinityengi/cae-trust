# Workstation scripts

- `train_member.py`: trains the Transolver members. It is a dry run unless `--execute` is given, and a GPU job
  also needs an approval file. Run `python scripts/workstation/train_member.py -h` for the options.
- `evaluate_ensembles.py`, `drag_split.py`, `export_training.py`: evaluation after training.
- `env.sh`: puts data, caches and runs on the disk named by `CAETRUST_DRIVE`. Source it first.
- `run-cases.sh` and helpers: solve four AirfRANS check cases with OpenFOAM, as described below.

The published check results were solved on a cluster instead (`scripts/claix/`). The steps below need Linux,
Docker, `git`, `tmux`, at least 16 threads and about 10 GB of free disk. Expect about 2.3 h per case.

## On the workstation
1. Install uv if it is missing: `curl -LsSf https://astral.sh/uv/install.sh | sh`, then reopen the shell.
2. `git clone git@github.com:infinityengi/cae-trust.git && cd cae-trust && uv sync`
3. Build the image (needs internet, a few minutes): `bash scripts/docker-build.sh openfoam`.
   The base tag `opencfd/openfoam-default:2112` is not digest-pinned, so the image id can differ from the
   laptop's `sha256:01213b5245c4`. Each result row records its `image_digest`; this is reported, not a pass criterion.
4. Fetch only the 4 cases (about 60 MB, not the 10 GB zip), verified against `cases.sha256.json`:
   `uv run python scripts/workstation/fetch_cases.py scripts/workstation/names.txt ~/cae-run/cases`
   Expect four `ok ... sha256 verified` lines and `ls ~/cae-run/cases | wc -l` = 4.
   Exit code 3 means the server ignored Range requests: use the fallback at the end of this file.
5. Run inside tmux so an ssh drop does not kill it:
   `tmux new -s cae` then
   `bash scripts/workstation/run-cases.sh scripts/workstation/names.txt ~/cae-run/cases ~/cae-run/out`
   Detach with `Ctrl-b d`, come back with `tmux attach -t cae`. It checks `nproc >= 16` and the image, runs a
   rehearsal (must print `REHEARSE OK`), then the cases one after another. It prints each case's wall time.
   It ends with `ALL CASES OK`. If it ends with `NOT DONE`, run the same command again: it resumes, skips ok
   rows and re-solves error rows.
6. `bash scripts/workstation/pack-results.sh ~/cae-run/out` writes `~/cae-run/out/results.tar` (a few KB).
   Copy it to the laptop, for example `scp ~/cae-run/out/results.tar <laptop>:~/` from the workstation.

## Back on the laptop
7. `mkdir -p ~/data/datasets/cae-trust/airfrans/resolve/m3-ws && tar -C ~/data/datasets/cae-trust/airfrans/resolve/m3-ws -xf ~/results.tar`
   Each file must be `resolve/m3-ws/<name>/results.jsonl`.
8. The merged summary is in `results/airfrans-resolve.json`.

## Troubleshooting
- `nproc < 16`: stop. Fewer ranks change the recipe, so the rows would not merge.
- `image ... missing`: step 3. `docker` permission denied: add your user to the docker group, or ask the admin.
- `no space left`: `df -h`, `docker system df`; free space, re-run step 5.
- ssh dropped: `tmux attach -t cae`. If tmux is gone (reboot), run step 5 again.
- A case row with status `error`: re-run step 5. Two errors on the same case: check the logs in
  `~/cae-run/out/<name>/` (never edit rows by hand).
- `cases.tar` and the case files are ODbL dataset files: never commit or share them.

## Fallback if step 4 exits with code 3
On the laptop: `scripts/claix/pack-cases.sh scripts/workstation/names.txt` writes `.local/claix/cases.tar`
(about 60 MB); `scp` it to the workstation and run `mkdir -p ~/cae-run/cases && tar -C ~/cae-run/cases -xf cases.tar`.
If the image build in step 3 fails, run `scripts/claix/export-image.sh` on the laptop, copy the tar.gz and
run `docker load -i` on the workstation.
