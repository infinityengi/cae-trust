#!/usr/bin/env bash
# Laptop: export the solver image for CLAIX (docker-archive tar.gz + source.json).
set -euo pipefail
cd "$(dirname "$0")/../.."
IMG=caetrust-openfoam:dev
OUT=.local/claix
mkdir -p "$OUT"
docker save "$IMG" | gzip > "$OUT/caetrust-openfoam_dev.tar.gz"
ID=$(docker image inspect --format '{{.Id}}' "$IMG")
SHA=$(sha256sum "$OUT/caetrust-openfoam_dev.tar.gz" | cut -d' ' -f1)
printf '{"docker_image_id": "%s", "tar_sha256": "%s"}\n' "$ID" "$SHA" > "$OUT/caetrust-openfoam_dev.source.json"
echo "wrote $OUT/caetrust-openfoam_dev.tar.gz and .source.json"
