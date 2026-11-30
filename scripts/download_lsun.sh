#!/usr/bin/env bash
# Run from the repository root.
# Downloads and unzips the LSUN scene LMDBs. These are the original LSUN images, with shorter side 256px.
# `process_lsun.py` is then used to decode each image and preprocess it.
#
# Source: http://dl.yf.io/lsun/scenes/
#
# Usage:
# scripts/download_lsun.sh [--split val|train] [CATEGORY...]
#
# Categories must be a list of bedroom, classroom, conference_room, dining_room, kitchn, living_room,
# restaurant, bridge, church_outdoor, tower.
# By default downloads the validation split and all seven indoor categories.
# Validation zips are about 5 MB (300 images each). Train zips are 2-43 GB each.
#
# Output: data/raw/lsun/<CATEGORY>_<SPLIT>_lmdb.zip and the unzipped folder <CATEGORY>_<SPLIT>_lmdb/.

set -euo pipefail
source "scripts/download_common.sh"

BASE="http://dl.yf.io/lsun/scenes"
OUT_DIR="$DATA_RAW/lsun"
mkdir -p "$OUT_DIR"

INDOOR="bedroom classroom conference_room dining_room kitchen living_room restaurant"
OUTDOOR="bridge church_outdoor tower"

split="val"
categories=""
while [ $# -gt 0 ]; do
    case "$1" in
    --split)
        split="$2"
        shift 2
        ;;
    -*) die "unknown option '$1'" ;;
    *)
        categories="$categories $1"
        shift
        ;;
    esac
done

case "$split" in
    val | train) ;;
    *) die "split must be val or train" ;;
esac

[ -n "$categories" ] || categories="$INDOOR"
for c in $categories; do
    case " $INDOOR $OUTDOOR " in
        *" $c "*) ;;
        *) die "unknown category '$c'" ;;
    esac
done

for c in $categories; do
    name="${c}_${split}_lmdb"
    echo "$name:"
    if [ -f "$OUT_DIR/$name/data.mdb" ]; then
        echo "Already unzipped: $OUT_DIR/$name"
        continue
    fi

    size="$(head_header "$BASE/$name.zip" content-length)"
    [ -n "$size" ] || die "could not get the size of $BASE/$name.zip"
    fetch "$BASE/$name.zip" "$OUT_DIR/$name.zip" "$size" ""

    tmp="$OUT_DIR/.unzip_$name"
    [ ! -e "$tmp" ] || die "$tmp exists from an interrupted run"

    unzip -q "$OUT_DIR/$name.zip" -d "$tmp"
    [ -f "$tmp/$name/data.mdb" ] || die "$tmp/$name/data.mdb not found"

    mv "$tmp/$name" "$OUT_DIR/$name"
    rmdir "$tmp"

    echo "Unzipped: $OUT_DIR/$name"
done

echo "Completed download and unzip of LSUN $split split for categories: $categories"
