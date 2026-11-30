# Shared functions for the download_*.sh scripts.
# Called via `source scripts/download_common.sh` from the other scripts.

DATA_RAW="./data/raw"
USER_AGENT="geometric-detection-data-script/0.1"

die() {
    echo "error: $*" >&2
    exit 1
}

# Print the size of a file.
file_size() {
    wc -c <"$1" | tr -d ' '
}

# Print the SHA-256 of a file.
sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

# Print the value of one response header (case-insensitive) of a HEAD request, after redirects.
# Usage: head_header URL HEADER_NAME [extra curl args...]
head_header() {
    local url="$1" name="$2"
    shift 2
    curl -sSIL --max-time 60 -A "$USER_AGENT" "$@" "$url" | tr -d '\r' |
        awk -v n="$(echo "$name" | tr '[:upper:]' '[:lower:]')" -F': ' 'tolower($1)==n {v=$2} END {print v}'
}

# Print human readable size
gb() {
    awk -v b="$1" 'BEGIN { if (b >= 1e9) printf "%.2f GB", b/1e9; else printf "%.1f MB", b/1e6 }'
}

# Download URL to DEST, then check the size and SHA-256.
# Usage: fetch URL DEST EXPECTED_SIZE EXPECTED_SHA256 [extra curl args...]
fetch() {
    local url="$1" dest="$2" size="$3" sha="$4"
    shift 4

    if [ -f "$dest" ]; then
        if [ "$(file_size "$dest")" = "$size" ]; then
            echo "Already downloaded: $dest"
            return 0
        fi
        die "Dest already exists with wrong size; delete it and run again: $dest"
    fi

    mkdir -p "$(dirname "$dest")"
    echo "Downloading $(basename "$dest") ($(gb "$size")) from $url..."
    curl -fL --progress-bar --retry 5 --retry-delay 10 --retry-all-errors -C - -A "$USER_AGENT" "$@" \
        -o "$dest.part" "$url" || die "download failed for $url (partial file at: $dest.part)"

    local got="$(file_size "$dest.part")"
    [ "$got" = "$size" ] || die "size mismatch for $dest.part: expected $size, got $got"
    if [ -n "$sha" ]; then
        echo "Checking SHA-256 ..."
        local actual="$(sha256_of "$dest.part")"
        [ "$actual" = "$sha" ] || die "SHA-256 mismatch for $dest.part: expected $sha, got $actual"
    else
        echo "Checksum skipped (no SHA-256 provided)"
    fi
    mv "$dest.part" "$dest"
    echo "Fetched $dest"
}
