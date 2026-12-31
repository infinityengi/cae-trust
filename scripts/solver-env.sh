# Source after workstation/env.sh. Only solver jobs need the private runtime.
: "${CAETRUST_HDD:?source scripts/workstation/env.sh first}"
export CAETRUST_SCRATCH="$CAETRUST_HDD/tmp/solver"
if [[ ${CAETRUST_CONTAINER_ENGINE:-apptainer} == apptainer &&
      -x $CAETRUST_HDD/tools/apptainer-1.6.1/usr/bin/apptainer ]]; then
    export PATH="$CAETRUST_HDD/tools/apptainer-1.6.1/usr/bin:$PATH"
    export APPTAINER_CONFIGDIR="$CAETRUST_HDD/tools/apptainer-config"
    export APPTAINER_CACHEDIR="$CAETRUST_HDD/cache/apptainer" APPTAINER_TMPDIR="$CAETRUST_HDD/tmp"
    export CAETRUST_CONTAINER_ENGINE=apptainer
    export CAETRUST_SIF_DIR="$CAETRUST_HDD/tools/sif"
fi
