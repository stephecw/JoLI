#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash recipes/setup_eval.sh {lagen|lidarcrafter|occany|mapanything}'
}
if [[ $# == 1 && $1 == --help ]]; then usage; exit 0; fi
if [[ $# != 1 ]]; then usage >&2; exit 2; fi
case "$1" in
    lagen)
        project=szzhou88/LaGen
        revision=adb9f8d4d5944b54f91ce1788c0993ad456c7ace ;;
    lidarcrafter)
        project=worldbench/LiDARCrafter
        revision=f42985a08fd1b742705841a1541bfe6c2960738d ;;
    occany)
        project=valeoai/OccAny
        revision=13d79e51dd42111171c10fd8d9bc4b9de296d06b ;;
    mapanything)
        project=facebookresearch/map-anything
        revision=3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9 ;;
    *) usage >&2; exit 2 ;;
esac

root=$(cd "$(dirname "$0")/.." && pwd)
cache="$root/.cache/evaluators"
target="$cache/${project##*/}"
mkdir -p "$cache"
exec 9>"$target.lock"
flock 9
patch_file="$root/recipes/occany-pillow.patch"
if [[ -e "$target" || -L "$target" ]]; then
    if [[ ! -d "$target/.git" || $(git -C "$target" rev-parse HEAD) != "$revision" ]]; then
        echo "Expected $project at $revision in $target. Move the existing directory aside and retry." >&2
        exit 1
    fi
    if ! git -C "$target" diff --quiet HEAD -- &&
       ! { [[ $1 == occany ]] && git -C "$target" diff --no-color --no-ext-diff --full-index HEAD -- | cmp -s - "$patch_file"; }; then
        echo "Tracked files in $target have local changes. Inspect the checkout before retrying." >&2
        exit 1
    fi
else
    staging=$(mktemp -d "$cache/.setup-$1.XXXXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    git -C "$staging" init --quiet
    git -C "$staging" remote add origin "https://github.com/$project.git"
    git -C "$staging" fetch --depth 1 origin "$revision"
    git -C "$staging" checkout --quiet --detach "$revision"
    git -C "$staging" submodule update --init --recursive
    mv -T "$staging" "$target"
fi
if [[ $1 == occany ]] && git -C "$target" diff --quiet HEAD --; then
    git -C "$target" apply "$patch_file"
fi
if [[ $1 == mapanything ]]; then
    python -m pip install -e "$target"
fi
echo "Ready: $project at $revision in $target"
