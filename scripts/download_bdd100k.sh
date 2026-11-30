#!/usr/bin/env bash
# Run from the repository root.
# Downloads the BDD100K images. These are real street scenes as 1280x720 dashcam frames.
#
# Source: http://dl.yf.io/bdd100k/
#
# Usage:
# scripts/download_bdd100k.sh [small|big]
#
# small (default):  bdd100k_images_10k.zip,  ~1.1 GB, 10,000 images
#                   split into 7k train, 1k val, 2k test
# big:              bdd100k_images_100k.zip, ~5.7 GB, 100,000 images
#
# Output: data/raw/bdd100k/.

set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/download_common.sh"

BASE="http://dl.yf.io/bdd100k"
OUT_DIR="$DATA_RAW/bdd100k"
variant="${1:-small}"
if [ "$variant" = "--help" ] || [ "$variant" = "-h" ]; then
    echo "Usage: $0 [small|big]"
    exit 0
fi
[ "$#" -le 1 ] || die "usage: $0 [small|big]"
if [ "$variant" = "small" ]; then
    variant="10k"
elif [ "$variant" = "big" ]; then
    variant="100k"
else
    die "unknown variant '$variant' (use small or big)"
fi

size="$(head_header "$BASE/bdd100k_images_$variant.zip" content-length)"
[ -n "$size" ] || die "could not get the size of $BASE/bdd100k_images_$variant.zip"
fetch "$BASE/bdd100k_images_$variant.zip" "$OUT_DIR/bdd100k_images_$variant.zip" "$size" ""

echo "Completed download of bdd100k_images_$variant.zip ($(gb "$size")) to $OUT_DIR"
