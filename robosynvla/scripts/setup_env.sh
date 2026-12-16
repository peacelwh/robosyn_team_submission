#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

TARGET="${1:-core}"
case "$TARGET" in core|act|dp|pi0|pi05|all) ;; *) die "Usage: $0 [core|act|dp|pi0|pi05|all]" ;; esac
require_repo_layout

PYPI_NO_PROXY="pypi.org,pypi.tuna.tsinghua.edu.cn,pyp.open3dv.site"
# Hosts that cannot reach the private DexSim index (port 2345 is often blocked
# on campus networks) can point ROBOSYN_DEXSIM_FIND_LINKS at a directory that
# holds dexsim_engine-0.4.3-cp311-cp311-manylinux_2_31_x86_64.whl.
DEXSIM_FIND_LINKS="${ROBOSYN_DEXSIM_FIND_LINKS:-http://pyp.open3dv.site:2345/simple/dexsim-engine/}"
PYPI_INDEX="${ROBOSYN_PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
# glibc < 2.35 (Ubuntu 20.04) cannot use the locked pymeshlab 2025.7 wheels;
# dexsim only needs >=2023.12.post3, whose wheels are manylinux_2_31.
# (getconf avoids the ldd|head SIGPIPE that trips `set -o pipefail`.)
GLIBC_MINOR="$(getconf GNU_LIBC_VERSION 2>/dev/null | sed -n 's/^glibc 2\.\([0-9]*\).*/\1/p' || true)"
LEGACY_GLIBC=false
[[ -n "$GLIBC_MINOR" && "$GLIBC_MINOR" -lt 35 ]] && LEGACY_GLIBC=true
export NO_PROXY="$PYPI_NO_PROXY"
export no_proxy="$PYPI_NO_PROXY"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-1}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"

setup_core() {
    if [[ ! -x "$CORE_ENV/bin/python" ]]; then
        command -v conda >/dev/null 2>&1 || die "conda is required"
        conda create --yes --prefix "$CORE_ENV" python=3.11 pip
    fi
    "$CORE_ENV/bin/python" -m pip install --retries 10 --timeout 120 --index-url https://pypi.org/simple --upgrade pip uv "huggingface_hub[cli,hf-transfer]>=0.34.2,<0.36"
    local -a core_extra=()
    $LEGACY_GLIBC && core_extra+=("pymeshlab==2023.12.post3")
    "$CORE_ENV/bin/uv" pip install --python "$CORE_ENV/bin/python" --default-index "$PYPI_INDEX" "numpy>=2,<2.3" "opencv-python<5" "opencv-python-headless<4.12" "${core_extra[@]}" -e "$EMBODICHAIN_ROOT" -e "$UPSTREAM_ROOT" \
        --find-links "$DEXSIM_FIND_LINKS" \
        --trusted-host pyp.open3dv.site
    if [[ ! -e "$CORE_ENV/lib/libEGL.so.1" || ! -e "$CORE_ENV/lib/libGLX.so.0" || ! -e "$CORE_ENV/lib/libOpenGL.so.0" || ! -e "$CORE_ENV/lib/libGLU.so" ]]; then
        conda install --yes --prefix "$CORE_ENV" -c conda-forge libegl libglvnd libopengl libglx libglu
    fi
    # FFmpeg shared libraries for video decoding.  The policy environments pin
    # torchcodec 0.4, which only loads FFmpeg 4-7 (libavutil.so.56-59); an
    # unpinned conda install pulls FFmpeg >= 8 and training then dies with
    # "Could not load libtorchcodec".  common.sh already puts $CORE_ENV/lib on
    # LD_LIBRARY_PATH, so pinning here serves every environment.
    # Evaluation-only nodes can skip it (ROBOSYN_SKIP_CONDA_FFMPEG=1): video decoding is
    # only needed to read training datasets, and conda's classic solver can take hours here.
    if [[ "${ROBOSYN_SKIP_CONDA_FFMPEG:-0}" != 1 ]] && ! ls "$CORE_ENV"/lib/libavutil.so.5[6-9] >/dev/null 2>&1; then
        conda install --yes --prefix "$CORE_ENV" -c conda-forge "ffmpeg>=6,<8"
    fi
    "$CORE_ENV/bin/python" -c "import embodichain, dexsim, robosynchallenge; print('core imports: OK')"
}


setup_locked_policy_sources() {
    local policy="$1"
    local dir="$2"
    local uv_bin="$3"
    local lock="$dir/uv.lock"
    local commit
    local source_dir
    local attempt

    if [[ "${ROBOSYN_LEROBOT_FROM_GIT:-0}" == 1 ]]; then
        "$uv_bin" pip install --python "$dir/.venv/bin/python" --no-deps "dexsim-engine==0.4.3" \
            --find-links "$DEXSIM_FIND_LINKS" --trusted-host pyp.open3dv.site
        if $LEGACY_GLIBC; then
            "$uv_bin" pip install --python "$dir/.venv/bin/python" --no-deps --default-index "$PYPI_INDEX" "pymeshlab==2023.12.post3"
        fi
        return 0
    fi
    commit="$(sed -n "s#.*github.com/huggingface/lerobot?rev=\\([0-9a-f]\\{40\\}\\).*#\\1#p" "$lock" | head -n 1)"
    [[ "$commit" =~ ^[0-9a-f]{40}$ ]] || die "Unable to read locked LeRobot commit for $policy"
    source_dir="$PROJECT_ROOT/data/cache/src/lerobot-$commit"
    mkdir -p "$PROJECT_ROOT/data/cache/src"
    if ! git -C "$source_dir" rev-parse --git-dir >/dev/null 2>&1; then
        git init -q "$source_dir"
        git -C "$source_dir" remote add origin https://github.com/huggingface/lerobot
    fi
    if ! git -C "$source_dir" cat-file -e "$commit^{commit}" 2>/dev/null; then
        for attempt in 1 2 3 4 5; do
            if GIT_LFS_SKIP_SMUDGE=1 git -C "$source_dir" fetch --depth=1 origin "$commit"; then
                break
            fi
            [[ "$attempt" -lt 5 ]] || die "Failed to fetch locked LeRobot commit $commit"
            note "Retrying LeRobot fetch ($attempt/5)"
        done
    fi
    git -C "$source_dir" checkout --detach --force "$commit"
    if [[ "${ROBOSYN_LEROBOT_FROM_GIT:-0}" != 1 ]]; then
        "$uv_bin" pip install --python "$dir/.venv/bin/python" --no-deps -e "$source_dir"
    fi
    "$uv_bin" pip install --python "$dir/.venv/bin/python" --no-deps "dexsim-engine==0.4.3" \
        --find-links "$DEXSIM_FIND_LINKS" \
        --trusted-host pyp.open3dv.site
    if $LEGACY_GLIBC; then
        "$uv_bin" pip install --python "$dir/.venv/bin/python" --no-deps --default-index "$PYPI_INDEX" "pymeshlab==2023.12.post3"
    fi
}
setup_policy() {
    local policy="$1"
    local dir="$UPSTREAM_ROOT/policy/$policy"
    [[ -f "$dir/pyproject.toml" ]] || die "Policy '$policy' is unavailable in current upstream."
    command -v uv >/dev/null 2>&1 && uv_bin="$(command -v uv)" || uv_bin="$CORE_ENV/bin/uv"
    local warp_wheel="$PROJECT_ROOT/data/cache/wheels/warp_lang-1.14.0-py3-none-manylinux_2_28_x86_64.whl"
    local warp_sha="70cd127d0e9109417099649fedf9d00f39f1307ccb7a6e9fb87661337868d7de"
    # 87 has no GitHub access, so the locked LeRobot commit is normally installed
    # from a local source checkout after the sync; hosts that can reach GitHub
    # may set ROBOSYN_LEROBOT_FROM_GIT=1 to let uv install it from the lock URL.
    local -a skip_packages=(--no-install-package dexsim-engine)
    [[ "${ROBOSYN_LEROBOT_FROM_GIT:-0}" == 1 ]] || skip_packages+=(--no-install-package lerobot)
    $LEGACY_GLIBC && skip_packages+=(--no-install-package pymeshlab)
    local use_local_warp=false
    if [[ "$policy" == pi0 || "$policy" == pi05 ]] && [[ -f "$warp_wheel" ]]; then
        if printf '%s  %s\n' "$warp_sha" "$warp_wheel" | sha256sum --check --status; then
            skip_packages+=(--no-install-package warp-lang)
            use_local_warp=true
        else
            die "Local warp-lang wheel failed checksum verification: $warp_wheel"
        fi
    fi
    (cd "$dir" && GIT_LFS_SKIP_SMUDGE=1 "$uv_bin" sync --python "$CORE_ENV/bin/python" --frozen "${skip_packages[@]}")
    if [[ "$use_local_warp" == true ]]; then
        "$uv_bin" pip install --python "$dir/.venv/bin/python" --no-deps "$warp_wheel"
    fi
    setup_locked_policy_sources "$policy" "$dir" "$uv_bin"
    if [[ "$policy" == pi0 || "$policy" == pi05 ]]; then
        replacement="$dir/src/openpi/models_pytorch/transformers_replace"
        site_packages="$dir/.venv/lib/python3.11/site-packages/transformers"
        [[ -d "$replacement" && -d "$site_packages" ]] || die "Transformer replacement paths missing for $policy"
        cp -a "$replacement/." "$site_packages/"
    fi
}

setup_core
if [[ "$TARGET" == all ]]; then
    for policy in act dp pi0 pi05; do setup_policy "$policy"; done
elif [[ "$TARGET" != core ]]; then
    setup_policy "$TARGET"
fi

note "Environment setup complete: $TARGET"
