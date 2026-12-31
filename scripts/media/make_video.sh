#!/usr/bin/env bash
# Build docs/media/cae-trust.mp4 from the slides and the gate animation. Needs ffmpeg.
#   uv run --with typst bash scripts/media/make_video.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python scripts/media/build_docs.py --png "$tmp"
python scripts/media/gate_demo.py --mp4 "$tmp/gate.mp4" --dpi 200 --hold 24
enc=(-r 30 -c:v libx264 -preset slow -crf 23 -pix_fmt yuv420p -an)
still() { ffmpeg -y -loglevel error -loop 1 -framerate 30 -t "$2" -i "$tmp/slide-$1.png" -vf scale=1920:1080 "${enc[@]}" "$tmp/$1.mp4"; }
still 01 4; still 02 6; still 03 5; still 04 7; still 05 6; still 06 7; still 09 6; still 10 7; still 11 6; still 12 6
ffmpeg -y -loglevel error -i "$tmp/gate.mp4" -vf scale=1920:1080 "${enc[@]}" "$tmp/demo.mp4"
ffmpeg -y -loglevel error -stream_loop 1 -i docs/figures/flow-particles.gif \
  -vf "scale=1920:-2:flags=lanczos,pad=1920:1080:0:(oh-ih)/2:color=0x0e1a22" "${enc[@]}" "$tmp/flow.mp4"
for part in 01 02 03 04 demo 05 06 flow 09 10 11 12; do echo "file '$tmp/$part.mp4'"; done >"$tmp/list.txt"
mkdir -p docs/media
ffmpeg -y -loglevel error -f concat -safe 0 -i "$tmp/list.txt" -c copy -movflags +faststart docs/media/cae-trust.mp4
