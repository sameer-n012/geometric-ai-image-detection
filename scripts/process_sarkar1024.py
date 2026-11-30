"""
Take a seeded subset of images from the Sarkar et al. 1024px Hugging Face sets.
Each set is one zip with a flat folder of JPEGs (10-50 GB per zip).
You can set HF_TOKEN if it helps.

For each set:
  - If data/raw/sarkar1024/<SET>.zip exists, read it locally.
  - If not, read the remote zip with HTTP range requests: one request for the zip index, then
    one request per sampled image. This way only the sampled images are downloaded.

Source: https://huggingface.co/datasets/amitabh3/Projective-Geometry-1024
Input:  data/raw/sarkar1024/<SET>.zip       (from download_sarkar1024.sh)
Output: data/processed/sarkar1024/<SET>/    (see data_common.py for the folder format).

Usage:
    uv run python scripts/process_sarkar1024.py SDXL_Indoor_1024 --n 200 --seed 123

"""

from __future__ import annotations

import argparse
import io
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

from data_common import DATA_PROCESSED, DATA_RAW, SetWriter, require_new_dir, seeded_sample

HF_BASE = "https://huggingface.co/datasets/amitabh3/Projective-Geometry-1024/resolve/main"

ALL_SETS = (
    "Indoor_Real_1024",
    "SDXL_Indoor_1024",
    "SDXL_Outdoor_1024",
    "PixArt_Indoor_1024",
    "PixArt_Outdoor_1024",
    "Kandinsky_Indoor_1024",
    "Kandinsky_Outdoor_1024",
    "Deepfloyd_Indoor_1024",
    "Deepfloyd_Outdoor_1024",
)

DEFAULT_SETS = ("Indoor_Real_1024", "SDXL_Indoor_1024", "SDXL_Outdoor_1024", "PixArt_Indoor_1024", "PixArt_Outdoor_1024")

USER_AGENT = "geometric-detection-data-script/0.1"
MAX_ATTEMPTS = 5
LOCAL_HEADER_EXTRA = 1024
LOCAL_HEADER_SIG = b"PK\x03\x04"


def parse_set(name: str) -> tuple[str, str, str]:
    parts = name.split("_")
    if name == "Indoor_Real_1024":
        return "real", "", "indoor"
    if len(parts) == 3 and parts[1] in ("Indoor", "Outdoor") and parts[2] == "1024":
        return "fake", parts[0], parts[1].lower()
    raise ValueError(f"Cannot parse set name {name!r}")


def _headers(extra: dict[str, str]) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT, **extra}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _with_retries[T](action: Callable[[], T], what: str) -> T:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return action()
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and exc.code < 500:
                raise
            error: Exception = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            error = exc
        if attempt == MAX_ATTEMPTS:
            raise ConnectionError(f"{what}: failed after {MAX_ATTEMPTS} attempts: {error}") from error
        time.sleep(2**attempt)

    raise ValueError("Why are we here?")

def remote_size(url: str) -> int:
    def head() -> int:
        req = urllib.request.Request(url, method="HEAD", headers=_headers({}))
        with urllib.request.urlopen(req, timeout=60) as resp:
            return int(resp.headers["Content-Length"])

    return _with_retries(head, f"HEAD {url}")


def range_get(url: str, start: int, end: int) -> bytes:

    def get() -> bytes:
        req = urllib.request.Request(url, headers=_headers({"Range": f"bytes={start}-{end}"}))
        with urllib.request.urlopen(req, timeout=120) as resp:
            # if range ignored, stop
            if resp.status != 206:
                raise ConnectionError(f"Server ignored the Range header (HTTP {resp.status}) for {url}")
            data = resp.read()
        if len(data) != end - start + 1:
            raise ConnectionError(f"Truncated read: got {len(data)} of {end - start + 1} bytes")
        return data

    return _with_retries(get, f"GET {url} bytes={start}-{end}")


class HttpRangeFile(io.RawIOBase):

    def __init__(self, url: str) -> None:
        super().__init__()
        self.url = url
        self.size = remote_size(url)
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer: bytearray | memoryview) -> int:
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        data = range_get(self.url, self.pos, self.pos + n - 1)
        buffer[:n] = data
        self.pos += n
        return n


def fetch_member(url: str, file_size: int, info: zipfile.ZipInfo) -> bytes:
    start = info.header_offset
    want = 30 + len(info.orig_filename.encode("utf-8")) + LOCAL_HEADER_EXTRA + info.compress_size

    data = range_get(url, start, min(start + want, file_size) - 1)
    if data[:4] != LOCAL_HEADER_SIG:
        raise ValueError(f"{info.filename}: no local file header at offset {start}")

    name_len, extra_len = struct.unpack("<HH", data[26:30])
    begin = 30 + name_len + extra_len
    end = begin + info.compress_size
    if end > len(data):
        # extra data needed, fetch again
        data += range_get(url, start + len(data), start + end - 1)

    payload = data[begin:end]

    if info.compress_type == zipfile.ZIP_STORED:
        raw = payload
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(payload, -zlib.MAX_WBITS)
    else:
        raise ValueError(f"{info.filename}: unsupported compression type {info.compress_type}")

    if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
        raise ValueError(f"{info.filename}: size or CRC mismatch after download")

    return raw


def image_members(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    return {i.filename: i for i in zf.infolist() if not i.is_dir() and i.filename.lower().endswith(".jpg")}


def process_set(name: str, n: int, seed: int, workers: int, raw_dir: Path, out_root: Path) -> None:
    label, generator, scene = parse_set(name)
    out_dir = out_root / name
    require_new_dir(out_dir)

    writer = SetWriter(out_dir, source="sarkar1024", subset=name, label=label, generator=generator, scene=scene)

    local_zip = raw_dir / f"{name}.zip"
    url = f"{HF_BASE}/{name}.zip"

    if local_zip.exists():
        print(f"{name}: reading local zip {local_zip}")

        with zipfile.ZipFile(local_zip) as zf:
            members = image_members(zf)
            picked = seeded_sample(list(members), n, seed)
            for member in picked:
                writer.add(member, PurePosixPath(member).stem, zf.read(member))

        source = str(local_zip)

    else:
        print(f"{name}: reading zip index from {url}")

        remote = HttpRangeFile(url)
        with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20)) as zf:
            members = image_members(zf)

        picked = seeded_sample(list(members), n, seed)
        print(f"{name}: {len(members)} images in zip, fetching {len(picked)} with {workers} workers")

        failed: list[str] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fetch_member, url, remote.size, members[m]): m for m in picked}

            for done, future in enumerate(as_completed(futures), start=1):
                member = futures[future]

                try:
                    writer.add(member, PurePosixPath(member).stem, future.result())
                except (OSError, RuntimeError, ValueError, zlib.error) as exc:
                    failed.append(f"{member}: {exc}")

                if done % 100 == 0:
                    print(f"  {done}/{len(picked)}")

        if failed:
            sys.exit(f"Error: {len(failed)} downloads failed in {name}")

        source = url

    writer.finish({"source_archive": source, "images_in_archive": len(members), "n": n, "seed": seed})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="*", choices=ALL_SETS)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW / "sarkar1024")
    parser.add_argument("--out-dir", type=Path, default=DATA_PROCESSED / "sarkar1024")
    args = parser.parse_args()

    sets: list[str] = args.sets or list(DEFAULT_SETS)
    unknown = [s for s in sets if s not in ALL_SETS]
    if unknown:
        parser.error(f"unknown set(s): {' '.join(unknown)}")

    for name in sets:
        process_set(name, args.n, args.seed, args.workers, args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
