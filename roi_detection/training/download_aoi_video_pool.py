"""Download the selected AOI video pool into cabinet directories.

PowerShell examples from the project root:
  python product_capture\scripts\download_aoi_video_pool.py --dry-run
  python product_capture\scripts\download_aoi_video_pool.py --per-cabinet 1
  python product_capture\scripts\download_aoi_video_pool.py

The source CSV is never modified. Rerunning skips completed files and resumes
*.part files when the HTTP server supports Range requests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import threading
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT / "audits/order_export_20261028/oss_smshj_com/aoi_video_pool_top5_cabinets.csv"
DEFAULT_OUTPUT = PROJECT / "datasets/order_export_20261028_videos"
ORDER_COLUMN = "\u5916\u90e8\u8ba2\u5355\u53f7"
URL_COLUMN = "\u89c6\u9891\u94fe\u63a5"
RESULT_FIELDS = [
    "timestamp_utc", "cabinet_id", "external_order_id", "source_excel_row",
    "video_url", "relative_path", "status", "bytes", "error",
]
SAFE_PART = re.compile(r"^[A-Za-z0-9_.-]+$")


class TransferLimiter:
    """Share request pacing and bandwidth limits across all workers."""

    def __init__(self, min_interval: float, max_mib_per_sec: float) -> None:
        self.min_interval = min_interval
        self.bytes_per_sec = max_mib_per_sec * 1024 * 1024
        self.lock = threading.Lock()
        self.next_request = 0.0
        self.next_chunk = 0.0

    def before_request(self) -> None:
        with self.lock:
            now = time.monotonic()
            ready = max(now, self.next_request)
            self.next_request = ready + self.min_interval
        if ready > now:
            time.sleep(ready - now)

    def after_chunk(self, byte_count: int) -> None:
        if self.bytes_per_sec <= 0:
            return
        with self.lock:
            now = time.monotonic()
            ready = max(now, self.next_chunk)
            self.next_chunk = ready + byte_count / self.bytes_per_sec
        if ready > now:
            time.sleep(ready - now)

    def pause_requests(self, seconds: float) -> None:
        with self.lock:
            self.next_request = max(self.next_request, time.monotonic() + seconds)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def merge_source_manifest(snapshot: Path, incoming: Path) -> None:
    """Index multiple download batches in the one video root without losing provenance."""
    def read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            return list(reader.fieldnames or []), list(reader)

    fields, rows = read(incoming)
    if not snapshot.is_file():
        merged = rows
    else:
        current_fields, merged = read(snapshot)
        if fields != current_fields:
            raise ValueError("Source manifest columns differ; cannot merge batches")
        by_url = {row[URL_COLUMN]: row for row in merged}
        for row in rows:
            url = row[URL_COLUMN]
            if url in by_url:
                if by_url[url] != row:
                    raise ValueError(f"Conflicting source row for video URL: {url}")
                continue
            by_url[url] = row
            merged.append(row)
    temporary = snapshot.with_name(snapshot.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged)
    temporary.replace(snapshot)


def load_records(manifest: Path) -> list[dict[str, str]]:
    records = []
    seen_paths = set()
    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        needed = {"source_excel_row", "url_path_device_id", ORDER_COLUMN, URL_COLUMN}
        missing = needed - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Manifest is missing columns: " + ", ".join(sorted(missing)))
        for csv_row, row in enumerate(reader, 2):
            cabinet = (row["url_path_device_id"] or "").strip()
            order = (row[ORDER_COLUMN] or "").strip()
            url = (row[URL_COLUMN] or "").strip()
            parsed = urlsplit(url)
            parts = parsed.path.strip("/").split("/")
            if parsed.scheme != "https" or parsed.hostname != "oss.smshj.com":
                raise ValueError(f"CSV row {csv_row}: unexpected URL scheme or host")
            if len(parts) != 5 or parts[:2] != ["resources", "videos"]:
                raise ValueError(f"CSV row {csv_row}: unexpected video URL path")
            filename = parts[4]
            if not cabinet or not SAFE_PART.fullmatch(cabinet):
                raise ValueError(f"CSV row {csv_row}: unsafe cabinet ID")
            if not order or not SAFE_PART.fullmatch(order):
                raise ValueError(f"CSV row {csv_row}: unsafe order ID")
            if parts[2].upper() != cabinet or parts[3] != order:
                raise ValueError(f"CSV row {csv_row}: URL cabinet/order mismatch")
            if filename not in (order + "_main.mp4", order + "_deputy.mp4"):
                raise ValueError(f"CSV row {csv_row}: URL filename/order mismatch")
            if parsed.query or parsed.fragment:
                raise ValueError(f"CSV row {csv_row}: unexpected URL query or fragment")
            relative = Path(cabinet) / filename
            if relative in seen_paths:
                raise ValueError(f"CSV row {csv_row}: duplicate destination {relative}")
            seen_paths.add(relative)
            records.append({
                "cabinet_id": cabinet,
                "external_order_id": order,
                "source_excel_row": row["source_excel_row"],
                "video_url": url,
                "relative_path": str(relative),
            })
    if not records:
        raise ValueError("No records found in manifest")
    return records


def select_records(records: list[dict[str, str]], per_cabinet: int, limit: int) -> list[dict[str, str]]:
    selected = []
    per_count = Counter()
    for record in records:
        cabinet = record["cabinet_id"]
        if per_cabinet and per_count[cabinet] >= per_cabinet:
            continue
        selected.append(record)
        per_count[cabinet] += 1
        if limit and len(selected) >= limit:
            break
    return selected


def download_one(record: dict[str, str], output: Path, timeout: float, retries: int, limiter: TransferLimiter) -> dict[str, object]:
    destination = output / record["relative_path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return {**record, "status": "skipped_existing", "bytes": destination.stat().st_size, "error": ""}
    partial = destination.with_name(destination.name + ".part")
    last_error = ""
    for attempt in range(retries):
        retry_delay = min(2 ** attempt, 8)
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "AOI-Video-Pool-Downloader/1.0", "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = Request(record["video_url"], headers=headers)
        limiter.before_request()
        try:
            with urlopen(request, timeout=timeout) as response:
                status = response.status
                content_type = response.headers.get("Content-Type", "").lower()
                if "text/html" in content_type or "application/json" in content_type:
                    raise ValueError(f"Unexpected content type: {content_type}")
                expected_total = None
                if status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", response.headers.get("Content-Range", ""))
                    if not match or int(match.group(1)) != offset:
                        raise ValueError("Invalid Content-Range for partial download")
                    if match.group(3) != "*":
                        expected_total = int(match.group(3))
                    mode = "ab"
                elif status == 200:
                    mode = "wb"
                    length = response.headers.get("Content-Length")
                    if length and length.isdigit():
                        expected_total = int(length)
                else:
                    raise ValueError(f"Unexpected HTTP status: {status}")
                with partial.open(mode) as stream:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        limiter.after_chunk(len(chunk))
                        stream.write(chunk)
            size = partial.stat().st_size
            if size == 0:
                raise OSError("Empty response")
            if expected_total is not None and size != expected_total:
                raise OSError(f"Incomplete video: {size}/{expected_total} bytes")
            partial.replace(destination)
            return {**record, "status": "resumed" if offset and status == 206 else "downloaded", "bytes": size, "error": ""}
        except HTTPError as exc:
            last_error = f"HTTP {exc.code}: {exc.reason}"
            if exc.code in (429, 503):
                retry_after = exc.headers.get("Retry-After", "").strip()
                if retry_after:
                    try:
                        seconds = float(retry_after) if retry_after.isdigit() else (
                            parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)
                        ).total_seconds()
                        retry_delay = max(retry_delay, min(max(seconds, 0.0), 120.0))
                    except (TypeError, ValueError, OverflowError):
                        pass
                limiter.pause_requests(retry_delay)
            if exc.code == 416 and offset:
                partial.unlink(missing_ok=True)
            elif exc.code not in (408, 429, 500, 502, 503, 504):
                break
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < retries:
            time.sleep(retry_delay)
    return {
        **record, "status": "failed",
        "bytes": partial.stat().st_size if partial.exists() else 0,
        "error": last_error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Input CSV, default: selected top-five cabinet manifest")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Unified video root; one folder per URL cabinet ID")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent downloads (default: 1; maximum: 4)")
    parser.add_argument("--min-interval", type=float, default=2.0, help="Minimum seconds between request starts (default: 2)")
    parser.add_argument("--max-mib-per-sec", type=float, default=2.0, help="Shared download speed limit in MiB/s (default: 2; 0 disables)")
    parser.add_argument("--retries", type=int, default=3, help="Attempts per video (default: 3)")
    parser.add_argument("--timeout", type=float, default=30.0, help="Network timeout in seconds (default: 30)")
    parser.add_argument("--per-cabinet", type=int, default=0, help="Download at most N videos from each cabinet")
    parser.add_argument("--limit", type=int, default=0, help="Download at most N videos total")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print plan without creating files")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4 or args.retries < 1 or args.timeout <= 0 or args.per_cabinet < 0 or args.limit < 0 or args.min_interval < 0 or args.max_mib_per_sec < 0:
        parser.error("workers must be 1-4; retries and timeout positive; limits and rate settings nonnegative")
    manifest = args.manifest.resolve()
    records = select_records(load_records(manifest), args.per_cabinet, args.limit)
    counts = Counter(record["cabinet_id"] for record in records)
    print(f"Validated {len(records)} video rows across {len(counts)} cabinets:")
    for cabinet, count in counts.items():
        print(f"  {cabinet}: {count}")
    print(f"Output: {args.output.resolve()}")
    if args.dry_run:
        print("Dry run: no files created and no network requests sent.")
        return 0

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / "source_manifest.csv"
    merge_source_manifest(snapshot, manifest)
    log_path = output / "download_results.csv"
    with log_path.open("a", encoding="utf-8-sig" if not log_path.exists() else "utf-8", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=RESULT_FIELDS)
        if log.tell() == 0:
            writer.writeheader()
        outcomes = Counter()
        limiter = TransferLimiter(args.min_interval, args.max_mib_per_sec)
        executor = ThreadPoolExecutor(max_workers=args.workers)
        futures = [executor.submit(download_one, record, output, args.timeout, args.retries, limiter) for record in records]
        try:
            for completed, future in enumerate(as_completed(futures), 1):
                result = future.result()
                outcomes[result["status"]] += 1
                writer.writerow({
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    **{key: result.get(key, "") for key in RESULT_FIELDS if key != "timestamp_utc"},
                })
                log.flush()
                if completed % 25 == 0 or completed == len(records) or result["status"] == "failed":
                    print(f"{completed}/{len(records)}  {result['status']}  {result['relative_path']}")
                    if result["status"] == "failed":
                        print(f"  {result['error']}", file=sys.stderr)
        except KeyboardInterrupt:
            for future in futures:
                future.cancel()
            print("Interrupted. Rerun the same command to continue.", file=sys.stderr)
            return 130
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
    summary = {
        "manifest": str(manifest), "manifest_sha256": file_sha256(manifest),
        "output": str(output), "selected_records": len(records),
        "cabinet_counts": dict(counts), "run_outcomes": dict(outcomes),
        "workers": args.workers, "min_interval_seconds": args.min_interval,
        "max_mib_per_sec": args.max_mib_per_sec,
        "result_log": str(log_path),
    }
    (output / "download_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["run_outcomes"], ensure_ascii=False))
    return 1 if outcomes["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
