# Shared functions for the download_*.sh scripts.
# Sourced by the dataset download scripts.

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_RAW="${DATA_RAW:-$REPO_ROOT/data/raw}"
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
    curl -fsSIL --max-time 60 -A "$USER_AGENT" "$@" "$url" | tr -d '\r' |
        awk -v n="$(echo "$name" | tr '[:upper:]' '[:lower:]')" -F': ' 'tolower($1)==n {v=$2} END {print v}'
}

# Hugging Face publishes the archive size and SHA-256 on its redirect response.
hf_archive_info() {
    local url="$1"
    local -a auth=()
    if [ -n "${HF_TOKEN:-}" ]; then
        auth=(-H "Authorization: Bearer $HF_TOKEN")
    fi
    curl -fsSI --max-time 60 -A "$USER_AGENT" "${auth[@]}" "$url" | tr -d '\r' |
        awk 'tolower($1)=="x-linked-size:" {size=$2}
             tolower($1)=="x-linked-etag:" {sha=$2; gsub(/"/, "", sha)}
             END {print size, sha}'
}

fetch_hf_archive() {
    local url="$1" dest="$2" metadata size sha
    local -a auth=()
    if [ -n "${HF_TOKEN:-}" ]; then
        auth=(-H "Authorization: Bearer $HF_TOKEN")
    fi
    metadata="$(hf_archive_info "$url")" || die "could not get archive metadata for $url"
    read -r size sha <<< "$metadata"
    [[ "$size" =~ ^[1-9][0-9]*$ && "$sha" =~ ^[[:xdigit:]]{64}$ ]] ||
        die "missing archive size or SHA-256 for $url"
    fetch "$url" "$dest" "$size" "$sha" "${auth[@]}"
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
    if [ ! -f "$dest.part" ] || [ "$(file_size "$dest.part")" -lt "$size" ]; then
        curl -fL --progress-bar --retry 3 --connect-timeout 20 -C - -A "$USER_AGENT" "$@" \
            -o "$dest.part" "$url" || die "download failed for $url (partial file at: $dest.part)"
    fi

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
