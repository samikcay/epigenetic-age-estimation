"""Download the public NCBI GEO GSE40279 series matrix (full or 256 KiB pilot) with resume and parallel ranges."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time
import urllib.error
import urllib.request

GSE40279_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE40nnn/GSE40279/matrix/"
    "GSE40279_series_matrix.txt.gz"
)
GPL13534_MANIFEST_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL13nnn/GPL13534/suppl/"
    "GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz"
)
HANNUM_71_URL = (
    "https://raw.githubusercontent.com/bio-learn/biolearn/master/biolearn/data/Hannum.csv"
)
PILOT_BYTES = 262_144
PILOT_SHA256 = "25d4c5828254d51649a8dc5acafe20bf43890c91b5dbd5a88fb40738ea515f58"
USER_AGENT = "epigenetic-age-estimation/1.0 (+https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279)"


def _head_info(url: str, timeout: int = 30) -> tuple[int, bool]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        length = int(resp.headers.get("Content-Length", "0"))
        accept_ranges = resp.headers.get("Accept-Ranges", "").lower() == "bytes"
        # NCBI exposes Content-Range even if Accept-Ranges header is omitted.
        return length, accept_ranges or length > 0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _download_range_to_part(
    url: str,
    part_path: Path,
    start: int,
    end: int,
    *,
    retries: int = 6,
    timeout: int = 60,
) -> int:
    expected = end - start + 1
    existing = part_path.stat().st_size if part_path.exists() else 0
    if existing == expected:
        return expected
    if existing > expected:
        part_path.unlink()
        existing = 0

    for attempt in range(1, retries + 1):
        cur_start = start + existing
        headers = {
            "User-Agent": USER_AGENT,
            "Range": f"bytes={cur_start}-{end}",
        }
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status not in (200, 206):
                    raise OSError(f"Unexpected HTTP status {status}")
                if status == 200 and cur_start > 0:
                    raise OSError("Server ignored Range header.")
                mode = "ab" if existing > 0 else "wb"
                with part_path.open(mode) as fh:
                    while True:
                        buf = resp.read(256 * 1024)
                        if not buf:
                            break
                        fh.write(buf)
                        existing += len(buf)
            if existing == expected:
                return expected
            raise OSError(f"Short read on {part_path.name}: got {existing}/{expected} bytes.")
        except (OSError, urllib.error.URLError) as err:
            if attempt == retries:
                raise OSError(f"Failed range {start}-{end} after {retries} attempts: {err}") from err
            time.sleep(min(2 * attempt, 15))
    return existing


def download_pilot(destination: Path, *, url: str = GSE40279_URL) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()
    _download_range_to_part(url, tmp_path, 0, PILOT_BYTES - 1)
    tmp_path.replace(destination)
    sha = _sha256_file(destination)
    print(f"Downloaded pilot ({destination.stat().st_size:,} bytes) to {destination}")
    print(f"SHA-256: {sha}")
    if sha != PILOT_SHA256:
        print(f"WARNING: Pilot SHA-256 differs from recorded checksum ({PILOT_SHA256}).")
    return destination


def download_full(
    destination: Path,
    *,
    url: str = GSE40279_URL,
    workers: int = 6,
    chunk_mb: int = 32,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    total_bytes, supports_ranges = _head_info(url)
    if total_bytes <= 0:
        raise OSError("Could not determine remote Content-Length.")

    if destination.exists() and destination.stat().st_size == total_bytes:
        sha = _sha256_file(destination)
        print(f"Already downloaded: {destination} ({total_bytes:,} bytes)")
        print(f"SHA-256: {sha}")
        return destination

    started = time.perf_counter()
    print(
        f"Downloading {destination.name} ({total_bytes / (1024 * 1024):.1f} MB) "
        f"with {workers} parallel streams...",
        flush=True,
    )

    parts_dir = destination.parent / f".{destination.name}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    chunk_size = chunk_mb * 1024 * 1024
    ranges: list[tuple[int, int, int, Path]] = []
    idx = 0
    pos = 0
    while pos < total_bytes:
        end = min(pos + chunk_size - 1, total_bytes - 1)
        part_path = parts_dir / f"part_{idx:04d}.bin"
        ranges.append((idx, pos, end, part_path))
        pos = end + 1
        idx += 1

    # Seed part_0000 from any existing partial download at destination if smaller than total_bytes.
    if destination.exists() and 0 < destination.stat().st_size < total_bytes:
        destination.unlink()

    completed_bytes = 0
    with ThreadPoolExecutor(max_workers=max(1, workers if supports_ranges else 1)) as pool:
        future_map = {
            pool.submit(_download_range_to_part, url, ppath, start, end): (i, end - start + 1)
            for i, start, end, ppath in ranges
        }
        done_chunks = 0
        for future in as_completed(future_map):
            chunk_idx, expected_len = future_map[future]
            got = future.result()
            completed_bytes += got
            done_chunks += 1
            elapsed = max(time.perf_counter() - started, 0.001)
            mb_done = completed_bytes / (1024 * 1024)
            mb_total = total_bytes / (1024 * 1024)
            speed_kbps = (completed_bytes / 1024.0) / elapsed
            print(
                f"  [{done_chunks}/{len(ranges)}] Chunk {chunk_idx:02d} done | "
                f"{mb_done:.1f}/{mb_total:.1f} MB ({100.0 * completed_bytes / total_bytes:.1f}%) | "
                f"avg {speed_kbps:.0f} KB/s",
                flush=True,
            )

    print("Assembling chunks and computing SHA-256...", flush=True)
    tmp_final = destination.with_suffix(destination.suffix + ".assembling")
    digest = hashlib.sha256()
    written = 0
    with tmp_final.open("wb") as out_fh:
        for _, _, _, part_path in ranges:
            with part_path.open("rb") as in_fh:
                while buf := in_fh.read(4 * 1024 * 1024):
                    out_fh.write(buf)
                    digest.update(buf)
                    written += len(buf)

    if written != total_bytes:
        raise OSError(f"Assembled size mismatch: wrote {written:,} bytes, expected {total_bytes:,}.")

    tmp_final.replace(destination)
    for _, _, _, part_path in ranges:
        part_path.unlink(missing_ok=True)
    try:
        parts_dir.rmdir()
    except OSError:
        pass

    elapsed = time.perf_counter() - started
    sha = digest.hexdigest()
    print(f"Download complete: {destination} ({written:,} bytes) in {elapsed:.1f}s")
    print(f"SHA-256: {sha}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Download only the 256 KiB prefix for the 50-probe pilot",
    )
    parser.add_argument(
        "--annotations",
        action="store_true",
        help="Also download GPL13534 Illumina 450K manifest (~61 MB) and Hannum (2013) 71-CpG list",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination path (defaults to data/raw/GSE40279_series_matrix.txt.gz or .first256k.gz)",
    )
    parser.add_argument("--workers", type=int, default=6, help="Parallel HTTP range connections (default: 6)")
    parser.add_argument("--chunk-mb", type=int, default=32, help="Chunk size in MiB per range request (default: 32)")
    args = parser.parse_args()

    if args.annotations:
        download_full(
            Path("data/raw/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz"),
            url=GPL13534_MANIFEST_URL,
            workers=args.workers,
            chunk_mb=min(args.chunk_mb, 8),
        )
        hannum_dest = Path("data/raw/hannum_2013_71_cpgs.csv")
        hannum_dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(HANNUM_71_URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            hannum_dest.write_bytes(resp.read())
        print(f"Downloaded Hannum 71-CpG reference to {hannum_dest} ({hannum_dest.stat().st_size:,} bytes)")
        return

    if args.pilot:
        dest = args.output or Path("data/raw/GSE40279_series_matrix.first256k.gz")
        download_pilot(dest)
    else:
        dest = args.output or Path("data/raw/GSE40279_series_matrix.txt.gz")
        download_full(dest, workers=args.workers, chunk_mb=args.chunk_mb)


if __name__ == "__main__":
    main()
