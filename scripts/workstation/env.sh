# Source from the checkout in a dedicated Bash shell. Do not change the user's global environment.
caetrust_storage() {
    local drive="${CAETRUST_DRIVE:?set CAETRUST_DRIVE to the data disk mount}" owner_dir root device usage dir
    owner_dir="$drive/$(id -un)"
    root="$owner_dir/cae-trust"
    device=$(findmnt -nro SOURCE -M "$drive") || return 1
    [[ -b $device && $(lsblk -dnro ROTA "$device") == 1 ]] || return 1
    [[ -O $owner_dir && -d $owner_dir && ! -L $owner_dir ]] || return 1
    usage=$(LC_ALL=C df --output=pcent "$HOME/workspace" | tail -1)
    [[ $usage =~ ^[[:space:]]*([0-9]+)%$ && ${BASH_REMATCH[1]} -lt 96 ]] || return 1
    for dir in "$root" "$root"/{tmp,cache,tools,data,runs}; do
        [[ ! -L $dir ]] || return 1
        [[ -d $dir ]] || mkdir -m 700 "$dir" || return 1
        [[ -O $dir && -w $dir && $(findmnt -nro SOURCE -T "$dir") == "$device" ]] || return 1
    done
    export CAETRUST_HDD="$root" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
    export UV_CACHE_DIR="$root/cache/uv" UV_PYTHON_INSTALL_DIR="$root/tools/python"
    export UV_PYTHON_PREFERENCE=only-managed
    export UV_PROJECT_ENVIRONMENT="$root/tools/project" PRE_COMMIT_HOME="$root/cache/pre-commit"
    export PIP_CACHE_DIR="$root/cache/pip" TORCH_HOME="$root/cache/torch" HF_HOME="$root/cache/hf"
    export PATH="$root/tools/hooks/bin:$HOME/.local/bin:$PATH"
    export CUDA_VISIBLE_DEVICES=""
}

caetrust_storage || {
    echo 'Workstation hold: verify the private HDD mount and SSD use (<96% to start).' >&2
    return 1
}
