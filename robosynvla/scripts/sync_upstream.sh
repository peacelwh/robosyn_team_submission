#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

mkdir -p "$PROJECT_ROOT"
EMB_TAG="${ROBOSYN_EMBODICHAIN_TAG:-v0.2.4}"

# Usage: sync_upstream.sh [--bundle <robosynchallenge.bundle>] [--embodichain-bundle <embodichain.bundle>]
# Hosts without GitHub access (87) receive git bundles produced elsewhere:
#   git bundle create rsc.bundle <old_commit>..main        (RoboSynChallenge)
#   git bundle create eb.bundle v0.2.3..refs/tags/v0.2.4    (EmbodiChain)
RSC_BUNDLE=""; EMB_BUNDLE=""
while (( $# )); do
    case "$1" in
        --bundle) RSC_BUNDLE="$2"; shift 2 ;;
        --embodichain-bundle) EMB_BUNDLE="$2"; shift 2 ;;
        *) die "unknown argument: $1" ;;
    esac
done

if [[ ! -e "$UPSTREAM_ROOT/.git" ]]; then
    git clone https://github.com/EDEM-AI/RoboSynChallenge.git "$UPSTREAM_ROOT"
fi
dirty="$(git -C "$UPSTREAM_ROOT" status --porcelain)"
# The project keeps one deliberate patch (pi05 dataset key aliases); stash it around the sync.
stashed=false
if [[ -n "$dirty" ]]; then
    if [[ "$dirty" == " M policy/pi05/src/openpi/training/config.py" ]]; then
        git -C "$UPSTREAM_ROOT" stash push -q -m "robosyn: pi05 config alias patch" -- policy/pi05/src/openpi/training/config.py
        stashed=true
    else
        die "Upstream worktree is dirty; preserve or commit those changes before syncing."
    fi
fi
if [[ -n "$RSC_BUNDLE" ]]; then
    git -C "$UPSTREAM_ROOT" bundle verify "$RSC_BUNDLE"
    git -C "$UPSTREAM_ROOT" fetch "$RSC_BUNDLE" main:refs/remotes/bundle/main
    git -C "$UPSTREAM_ROOT" merge --ff-only refs/remotes/bundle/main
else
    git -C "$UPSTREAM_ROOT" fetch origin main
    git -C "$UPSTREAM_ROOT" merge --ff-only origin/main
fi
$stashed && git -C "$UPSTREAM_ROOT" stash pop -q

if [[ ! -e "$EMBODICHAIN_ROOT/.git" ]]; then
    git clone --branch "$EMB_TAG" https://github.com/DexForce/EmbodiChain.git "$EMBODICHAIN_ROOT"
fi
if [[ -n "$EMB_BUNDLE" ]]; then
    git -C "$EMBODICHAIN_ROOT" bundle verify "$EMB_BUNDLE"
    git -C "$EMBODICHAIN_ROOT" fetch "$EMB_BUNDLE" "refs/tags/$EMB_TAG:refs/tags/$EMB_TAG"
elif ! git -C "$EMBODICHAIN_ROOT" rev-parse -q --verify "refs/tags/$EMB_TAG" >/dev/null; then
    git -C "$EMBODICHAIN_ROOT" fetch origin "refs/tags/$EMB_TAG:refs/tags/$EMB_TAG"
fi
git -C "$EMBODICHAIN_ROOT" checkout -q "$EMB_TAG"
emb_tag="$(git -C "$EMBODICHAIN_ROOT" describe --tags --exact-match 2>/dev/null || true)"
[[ "$emb_tag" == "$EMB_TAG" ]] || die "Expected EmbodiChain $EMB_TAG, found '${emb_tag:-untagged}'."
note "Re-install EmbodiChain editable metadata in every environment: uv pip install --no-deps -e EmbodiChain (see setup_env.sh)"

note "RoboSynChallenge $(git -C "$UPSTREAM_ROOT" rev-parse HEAD)"
note "EmbodiChain $(git -C "$EMBODICHAIN_ROOT" rev-parse HEAD) ($emb_tag)"
note "Review changes, then update VERSION_LOCK.json deliberately."
