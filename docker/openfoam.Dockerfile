FROM opencfd/openfoam-default:2112

# NACA_simulation is ODbL-1.0; it is fetched at build time, never vendored into this repo,
# and the image is local only (not pushed).
ARG NACA_SHA=2dbf00c5ecbb8d6cef720db1e72c1fe40307eeab

USER root
# Without this, python3-matplotlib pulls tzdata, which stops the build at an interactive timezone prompt.
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 python3-numpy python3-yaml python3-matplotlib python3-seaborn curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/NACA_simulation \
    && curl -fsSL "https://codeload.github.com/Extrality/NACA_simulation/tar.gz/${NACA_SHA}" \
        | tar -xz -C /opt/NACA_simulation --strip-components=1 \
    && chmod -R a+rX /opt/NACA_simulation

ENV MPLBACKEND=Agg
# The dataset recipe uses 16 MPI ranks; the laptop has 12 physical cores.
ENV OMPI_MCA_rmaps_base_oversubscribe=1

# Source the OpenFOAM environment for a plain `<image> <cmd>` run as any user.
RUN printf '%s\n' '#!/bin/bash' \
    'for f in /usr/lib/openfoam/openfoam*/etc/bashrc; do [ -f "$f" ] && . "$f"; done' \
    'exec "$@"' > /usr/local/bin/caetrust-entrypoint \
    && chmod 755 /usr/local/bin/caetrust-entrypoint
ENTRYPOINT ["/usr/local/bin/caetrust-entrypoint"]

WORKDIR /case
