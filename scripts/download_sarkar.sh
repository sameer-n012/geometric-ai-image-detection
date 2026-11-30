#!/usr/bin/env bash
# Download the four paired SDXL and PixArt archives from the paper's 256px release.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/download_common.sh"

HF_BASE="https://huggingface.co/datasets/amitabh3/Projective-Geometry/resolve/35bb972"
OUT_DIR="$DATA_RAW/sarkar"

case "${1:-}" in
    --help|-h)
        echo "Usage: $0 [--recent]"
        echo "Use --recent for the small recent-image test release (~66 MB)."
        echo "With no flag, download the four standard E1 archives (~19 GB)."
        exit 0
        ;;
    --recent)
        sets=(Recent_SDXL_Indoor Recent_Pixart_Indoor Recent_SDXL_Outdoor Recent_Pixart_Outdoor)
        ;;
    '')
        sets=(SDXL_Indoor PixArt_Indoor SDXL_Outdoor PixArt_Outdoor)
        ;;
    *) die "usage: $0 [--recent]" ;;
esac
[ "$#" -le 1 ] || die "usage: $0 [--recent]"

for name in "${sets[@]}"; do
    fetch_hf_archive "$HF_BASE/$name.zip" "$OUT_DIR/$name.zip"
done
