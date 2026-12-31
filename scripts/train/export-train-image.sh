#!/usr/bin/env bash
# Laptop: export the GPU training image (docker-archive tar.gz + source.json).
set -euo pipefail
cd "$(dirname "$0")/../.."
IMG=caetrust-train:dev
OUT=.local/train
mkdir -p "$OUT"
docker save "$IMG" | gzip > "$OUT/caetrust-train_dev.tar.gz"
ID=$(docker image inspect --format '{{.Id}}' "$IMG")
SHA=$(sha256sum "$OUT/caetrust-train_dev.tar.gz" | cut -d' ' -f1)
printf '{"docker_image_id": "%s", "tar_sha256": "%s"}\n' "$ID" "$SHA" > "$OUT/caetrust-train_dev.source.json"
echo "wrote $OUT/caetrust-train_dev.tar.gz and .source.json"
