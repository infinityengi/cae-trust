# GPU training image. CUDA line pinned to cu126 (decision R4 is recorded by the
# first GPU run). No ENTRYPOINT: Apptainer skips it, so all
# environment is set with ENV (see commit 0312eff).
FROM pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
# uv pinned to the laptop version that wrote uv.lock (revision 2 needs uv >= 0.6).
COPY --from=ghcr.io/astral-sh/uv:0.7.10 /uv /usr/local/bin/uv
WORKDIR /app
# README.md: pyproject.toml sets readme, hatchling needs it to build the project.
COPY pyproject.toml uv.lock README.md ./
COPY src/ src/
# Managed Python lives in /opt/python (not /root) so non-root Apptainer users can read it.
# --reinstall-package: the synced torch 2.15.0+cpu already satisfies ==2.15.0.
# requires-python is 3.12: uv installs its managed Python 3.12 if the base differs.
RUN uv python install 3.12 \
    && uv sync --frozen --no-dev --python 3.12 \
    && uv pip install --python /opt/venv/bin/python \
        --index-url https://download.pytorch.org/whl/cu126 \
        --reinstall-package torch torch==2.15.0 \
    && chmod -R a+rX /opt/venv /opt/python /app
