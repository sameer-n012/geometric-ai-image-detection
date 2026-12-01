#!/usr/bin/env bash
# Run from the repository root.
# Downloads the pretrained DeepLSD weights used by `geometric_detection.lines`.
#
# Source: https://github.com/cvg/DeepLSD
#
# Usage:
# scripts/download_weights.sh
#
# Output: data/raw/weights/deeplsd_md.tar (~100 MB).

set -euo pipefail
source "scripts/download_common.sh"

URL="https://cvg-data.inf.ethz.ch/DeepLSD/deeplsd_md.tar"
OUT_DIR="$DATA_RAW/weights"
mkdir -p "$OUT_DIR"

size="$(head_header "$URL" content-length)"
[ -n "$size" ] || die "could not get the size of $URL"
fetch "$URL" "$OUT_DIR/deeplsd_md.tar" "$size" ""

echo "Completed download of deeplsd_md.tar ($(gb "$size")) to $OUT_DIR"
