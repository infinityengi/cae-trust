#!/usr/bin/env bash
# Build a caetrust image: docker-build.sh NAME [--dry-run]
set -euo pipefail
usage() { echo "usage: $0 {openfoam|calculix|train} [--dry-run]" >&2; exit 2; }
[ $# -ge 1 ] || usage
name="$1"
case "$name" in openfoam | calculix | train) ;; *) usage ;; esac
dry=0
if [ $# -ge 2 ]; then [ "$2" = "--dry-run" ] && dry=1 || usage; fi
cmd=(docker build -f "docker/${name}.Dockerfile" -t "caetrust-${name}:dev" .)
if [ "$dry" = 1 ]; then echo "${cmd[*]}"; exit 0; fi
exec "${cmd[@]}"
