# CalculiX (ccx) for the bracket solves and gmsh (OpenCASCADE kernel) for meshing.
# Both are GPL: they run only inside this container, never imported.
FROM ubuntu:24.04
# Avoids interactive tzdata prompts that hang a build (lesson L14).
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends calculix-ccx gmsh \
    && rm -rf /var/lib/apt/lists/*
ENV OMP_NUM_THREADS=1
WORKDIR /case
