#!/usr/bin/env bash
# Run from the repository root.
# Downloads the Sarkar et al. 1024px image sets from Hugging Face.
#
# Source: https://huggingface.co/datasets/amitabh3/Projective-Geometry-1024
#
# Usage:
# scripts/download_sarkar1024.sh --list         # show sets and sizes
# scripts/download_sarkar1024.sh SET [SET...]   # download whole zips
#
# Output: data/raw/sarkar1024/.

set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/download_common.sh"

HF_BASE="https://huggingface.co/datasets/amitabh3/Projective-Geometry-1024/resolve/main"
OUT_DIR="$DATA_RAW/sarkar1024"

SETS="Indoor_Real_1024 SDXL_Indoor_1024 SDXL_Outdoor_1024 PixArt_Indoor_1024 PixArt_Outdoor_1024
Kandinsky_Indoor_1024 Kandinsky_Outdoor_1024 Deepfloyd_Indoor_1024 Deepfloyd_Outdoor_1024"

is_known_set() {
    local s
    for s in $SETS; do [ "$s" = "$1" ] && return 0; done
    return 1
}

if [ "$#" -eq 0 ] || [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
    echo "Usage: $0 --list | SET [SET...]"
    printf 'Available sets:\n%s\n' "$SETS"
    exit 0
fi

# check if $1 is --list
if [ "${1:-}" = "--list" ]; then
    for s in $SETS; do
        metadata="$(hf_archive_info "$HF_BASE/$s.zip")" || die "could not get the size of $s"
        read -r size sha <<< "$metadata"
        [[ "$size" =~ ^[1-9][0-9]*$ ]] || die "could not get the size of $s"
        printf "%-24s %s\n" "$s" "$(gb "$size")"
    done
    exit 0
fi

for s in "$@"; do
    is_known_set "$s" || die "unknown set '$s'"
done

for s in "$@"; do
    fetch_hf_archive "$HF_BASE/$s.zip" "$OUT_DIR/$s.zip"
done

echo "Completed download of $* to $OUT_DIR"
