#!/usr/bin/env bash
# Run from the repository root.
# Downloads the Sarkar et al. 1024px image sets from Hugging Face.
# `process_sarkar1024.py` is then used to decode each image and preprocess it.
#
# Source: https://huggingface.co/datasets/amitabh3/Projective-Geometry-1024
#
# Usage:
# scripts/download_sarkar1024.sh --list         # show sets and sizes
# scripts/download_sarkar1024.sh SET [SET...]   # download whole zips
#
# Output: data/raw/sarkar1024/.

set -euo pipefail
source "scripts/download_common.sh"

HF_BASE="https://huggingface.co/datasets/amitabh3/Projective-Geometry-1024/resolve/main"
OUT_DIR="$DATA_RAW/sarkar1024"
mkdir -p "$OUT_DIR"

SETS="Indoor_Real_1024 SDXL_Indoor_1024 SDXL_Outdoor_1024 PixArt_Indoor_1024 PixArt_Outdoor_1024
Kandinsky_Indoor_1024 Kandinsky_Outdoor_1024 Deepfloyd_Indoor_1024 Deepfloyd_Outdoor_1024"

auth_args=()
if [ -n "${HF_TOKEN:-}" ]; then
    auth_args=(-H "Authorization: Bearer $HF_TOKEN")
fi

is_known_set() {
    local s
    for s in $SETS; do [ "$s" = "$1" ] && return 0; done
    return 1
}

hf_size() { head_header "$HF_BASE/$1.zip" x-linked-size ${auth_args[@]+"${auth_args[@]}"}; }
hf_sha256() { head_header "$HF_BASE/$1.zip" x-linked-etag ${auth_args[@]+"${auth_args[@]}"} | tr -d '"'; }

# check if $1 is --list
if [ "${1:-}" = "--list" ]; then
    for s in $SETS; do
        size="$(hf_size "$s")"
        [ -n "$size" ] || die "could not get the size of $s"
        printf "%-24s %s\n" "$s" "$(gb "$size")"
    done
    exit 0
fi

for s in "$@"; do
    is_known_set "$s" || die "unknown set '$s'"
done

for s in "$@"; do
    size="$(hf_size "$s")"
    sha="$(hf_sha256 "$s")"
    [ -n "$size" ] && [ -n "$sha" ] || die "could not get size/SHA-256 of $s from HF"
    fetch "$HF_BASE/$s.zip" "$OUT_DIR/$s.zip" "$size" "$sha" ${auth_args[@]+"${auth_args[@]}"}
done

echo "Completed download of $* to $OUT_DIR"
echo "Next: uv run python scripts/process_sarkar1024.py $*"
