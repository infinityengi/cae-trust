#!/usr/bin/env bash
# Rehearsal for solver launches: one tiny gmsh mesh and one one-element CalculiX solve.
# Use the same engine, image checks and scratch location as the solver jobs.
# M2 extends this with one coarse bracket design end to end (`python -m caetrust.data.bracket rehearse`).
set -euo pipefail
IMAGE="${CAETRUST_CCX_IMAGE:-caetrust-calculix:dev}"
root="$(cd "$(dirname "$0")/.." && pwd)"
# Stale-checkout guard: a job must run the merged code.
# Fail when this checkout is missing main-branch commits that touch code, configs or deps.
for base in main; do
    git -C "$root" rev-parse -q --verify "$base^{commit}" >/dev/null || continue
    behind="$(git -C "$root" log --oneline "HEAD..$base" -- src configs scripts pyproject.toml uv.lock)"
    if [ -n "$behind" ]; then
        echo "$behind" | head -5
        echo "REHEARSE FAIL: checkout is behind $base in code paths; run git merge --ff-only $base"
        exit 1
    fi
    break
done
cd "$root"
if [[ -n ${CAETRUST_HDD:-} ]]; then
    source scripts/solver-env.sh
fi
require_image() {
    uv run --frozen python -c '
import sys
from caetrust.solvers.container import engine, image_available
if not image_available(sys.argv[1]):
    sys.exit(f"REHEARSE FAIL: image {sys.argv[1]} missing for {engine()}")
' "$1"
}
require_image "$IMAGE"
scratch="$(uv run --frozen python -c 'from caetrust.solvers.container import scratch_root; print(scratch_root())')"
work="$(mktemp -d -p "$scratch" rehearse.XXXXXX)"
trap 'rm -rf "$work"' EXIT
run() {
    uv run --frozen python -c '
import sys
from pathlib import Path
from caetrust.solvers.container import docker_run
print(docker_run(sys.argv[3:], Path(sys.argv[1]), image=sys.argv[2]))
' "$work" "$IMAGE" "$@"
}

cat >"$work/box.geo" <<'EOF'
SetFactory("OpenCASCADE");
Box(1) = {0, 0, 0, 0.02, 0.01, 0.01};
Physical Volume("solid") = {1};
Mesh.ElementOrder = 2;
Mesh.MeshSizeMax = 0.005;
Mesh.MshFileVersion = 2.2;
EOF
t0=$(date +%s.%N)
run gmsh -3 box.geo -o box.msh -format msh22 >"$work/gmsh.log" 2>&1 || {
    tail -20 "$work/gmsh.log"
    echo "REHEARSE FAIL: gmsh"
    exit 1
}
grep -q '^\$Elements' "$work/box.msh" || { echo "REHEARSE FAIL: gmsh wrote no elements"; exit 1; }

# one C3D10 tet, base face fixed, point load on the apex
cat >"$work/tiny.inp" <<'EOF'
*NODE
1, 0., 0., 0.
2, 1., 0., 0.
3, 0., 1., 0.
4, 0., 0., 1.
5, 0.5, 0., 0.
6, 0.5, 0.5, 0.
7, 0., 0.5, 0.
8, 0., 0., 0.5
9, 0.5, 0., 0.5
10, 0., 0.5, 0.5
*ELEMENT, TYPE=C3D10, ELSET=EALL
1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
*NSET, NSET=FIX
1, 2, 3, 5, 6, 7
*NSET, NSET=NOUT, GENERATE
1, 10, 1
*BOUNDARY
FIX, 1, 3
*MATERIAL, NAME=STEEL
*ELASTIC
2.1e11, 0.3
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL
*STEP
*STATIC
*CLOAD
4, 3, 1000.
*NODE PRINT, NSET=NOUT
U
*EL PRINT, ELSET=EALL
S
*END STEP
EOF
run ccx -i tiny >"$work/ccx.log" 2>&1 || {
    tail -20 "$work/ccx.log"
    echo "REHEARSE FAIL: ccx"
    exit 1
}
grep -q 'displacements' "$work/tiny.dat" || { echo "REHEARSE FAIL: no displacements in tiny.dat"; exit 1; }
grep -q 'stresses' "$work/tiny.dat" || { echo "REHEARSE FAIL: no stresses in tiny.dat"; exit 1; }
t1=$(date +%s.%N)
echo "REHEARSE OK: gmsh + ccx in $IMAGE, $(awk "BEGIN{printf \"%.1f\", $t1-$t0}") s"
uv run --frozen python -m caetrust.data.bracket rehearse

# M3: one NACA 0012 case, 5 iterations on 16 ranks, through mesh, solve, foamToVTK, post and forces
OF_IMAGE="${CAETRUST_OF_IMAGE:-caetrust-openfoam:dev}"
require_image "$OF_IMAGE"
uv run --frozen python -m caetrust.solvers.openfoam rehearse
