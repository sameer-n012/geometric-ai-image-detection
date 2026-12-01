#!/usr/bin/env bash
# Run from the repository root.
# Downloads the phone photos: a 151-photo subset of LAION-Mobile (75 indoor, 76 outdoor).
#
# Source: https://huggingface.co/datasets/aluo7/cs543-geometric-ai-image-detection-real-photos
#
# Usage:
# scripts/download_phone.sh
#
# Output:
#   data/raw/phone/<scene>/<laion_image_id>.<ext>       photos (input of process_phone.py)
#   data/raw/phone_meta/e0_real_photos.csv              metadata (CRLF line endings removed)
#   data/raw/phone_meta/download_status.csv             per photo: ok / cached / http_<code> / sha_mismatch / bad_row
#   data/raw/phone_meta/revision.txt                    dataset commit used

set -euo pipefail
source "scripts/download_common.sh"

DATASET="aluo7/cs543-geometric-ai-image-detection-real-photos"
CSV_NAME="e0_real_photos.csv"
EXPECTED_HEADER="laion_image_id,url,scene,make,model,lens_model,focal_length_35mm,lens_group,width,height,sha256"
PHOTO_DIR="$DATA_RAW/phone"

META_DIR="$DATA_RAW/phone_meta"
TMP_DIR="$META_DIR/tmp"

revision="main"

mkdir -p "$PHOTO_DIR/indoor" "$PHOTO_DIR/outdoor" "$TMP_DIR"

commit="$(head_header "https://huggingface.co/datasets/$DATASET/resolve/$revision/data/$CSV_NAME" x-repo-commit)"
[ -n "$commit" ] || die "could not resolve dataset"

csv="$META_DIR/$CSV_NAME"
curl -fsSL --retry 3 -A "$USER_AGENT" -o "$csv.part" \
    "https://huggingface.co/datasets/$DATASET/resolve/$commit/data/$CSV_NAME" ||
    die "could not download $CSV_NAME"

# handle crlf endings
tr -d '\r' <"$csv.part" >"$csv"
rm -f "$csv.part"
echo "$commit" >"$META_DIR/revision.txt"

header="$(head -n 1 "$csv")"
[ "$header" = "$EXPECTED_HEADER" ] || die "unexpected CSV header: $header"
total="$(tail -n +2 "$csv" | grep -c .)"
echo "Dataset commit $commit: $total photos"

status_file="$META_DIR/download_status.csv"
echo "laion_image_id,scene,status,path" >"$status_file"
n_ok=0
n_cached=0
n_failed=0
i=0

while IFS=, read -r id url scene make model lens f35 group width height sha; do
    i=$((i + 1))

    if ! [[ "$id" =~ ^[0-9]+$ && "$url" =~ ^https?:// && "$sha" =~ ^[0-9a-f]{64}$ ]] ||
        { [ "$scene" != "indoor" ] && [ "$scene" != "outdoor" ]; }; then
        echo "[$i/$total] $id: bad row, skipped"
        echo "$id,$scene,bad_row," >>"$status_file"
        n_failed=$((n_failed + 1))
        continue
    fi

    path_part="${url%%[?#]*}"
    ext="$(echo "${path_part##*.}" | tr '[:upper:]' '[:lower:]')"
    case "$ext" in jpg | jpeg | png | heic | heif) ;; *) ext="jpg" ;; esac
    dest="$PHOTO_DIR/$scene/$id.$ext"

    if [ -f "$dest" ] && [ "$(sha256_of "$dest")" = "$sha" ]; then
        echo "$id,$scene,cached,$dest" >>"$status_file"
        n_cached=$((n_cached + 1))
        continue
    fi

    tmp="$TMP_DIR/$id.part"
    code="$(curl -sS -L --retry 3 --retry-delay 5 --connect-timeout 20 --max-time 300 -A "$USER_AGENT" \
        -o "$tmp" -w '%{http_code}' "$url" </dev/null 2>/dev/null)" || code="${code:-000}"

    if [ "$code" != "200" ]; then
        rm -f "$tmp"
        echo "[$i/$total] $id: HTTP $code ($url)"
        echo "$id,$scene,http_$code," >>"$status_file"
        n_failed=$((n_failed + 1))
        continue
    fi
    if [ "$(sha256_of "$tmp")" != "$sha" ]; then
        rm -f "$tmp"
        echo "[$i/$total] $id: SHA-256 mismatch"
        echo "$id,$scene,sha_mismatch," >>"$status_file"
        n_failed=$((n_failed + 1))
        continue
    fi

    mv "$tmp" "$dest"
    echo "$id,$scene,ok,$dest" >>"$status_file"
    n_ok=$((n_ok + 1))
    if [ $((n_ok % 10)) -eq 0 ]; then
        echo "  [$i/$total] $n_ok downloaded"
    fi
done < <(tail -n +2 "$csv")

rmdir "$TMP_DIR" 2>/dev/null || true

have=$((n_ok + n_cached))
indoor="$(grep -c ',indoor,\(ok\|cached\),' "$status_file" || true)"
outdoor="$(grep -c ',outdoor,\(ok\|cached\),' "$status_file" || true)"
echo "Completed: $have/$total photos present ($n_ok new, $n_cached cached, $n_failed failed): $indoor indoor, $outdoor outdoor"
