"""Conservatively recover device-like IDs from standard video URLs.

Only URLs whose `/resources/videos/{id}/{order}/{order}_main.mp4` structure
agrees with the external order ID are included. The recovered ID is a URL
path identifier, not a verified physical cabinet ID.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse


def order_time(order: str) -> datetime | None:
    match = re.search(r"20\d{12}", order)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(), "%Y%m%d%H%M%S")
    except ValueError:
        return None


def parse_time(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.strip().replace("/", "-"))
    except ValueError:
        return None


def quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[round((len(ordered) - 1) * fraction)], 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    domains = Counter()
    url_layouts = Counter()
    examples = defaultdict(list)
    start_deltas = defaultdict(list)
    review_durations = []
    output_csv = args.output_dir / "recovered_standard_video_device.csv"
    with args.csv.open(encoding="utf-8-sig", newline="") as source, output_csv.open("w", encoding="utf-8-sig", newline="") as destination:
        reader = csv.DictReader(source)
        fields = ["excel_row", "external_order_id", "video_url", "url_path_device_id", "spreadsheet_device_value", "url_verification"]
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        for row_number, row in enumerate(reader, 2):
            order = (row.get("外部订单号") or "").strip()
            url = (row.get("视频链接") or "").strip()
            if not order or not url:
                continue
            counts["valid_orders"] += 1
            parsed_url = urlparse(url)
            domains[parsed_url.netloc.lower()] += 1
            parts = parsed_url.path.strip("/").split("/")
            is_mp4 = parsed_url.path.lower().endswith(".mp4")
            if not is_mp4:
                layout = "no_mp4_suffix"
            else:
                layout = "other_mp4"
                for i, part in enumerate(parts):
                    if part == "videos" and len(parts) == i + 4:
                        path_id, path_order, filename = parts[i + 1: i + 4]
                        filename_order = re.sub(r"_(main|deputy)\.mp4$", "", filename, flags=re.IGNORECASE)
                        if path_order == order and filename_order == order and path_id:
                            layout = "standard_order_verified"
                            writer.writerow({
                                "excel_row": row_number,
                                "external_order_id": order,
                                "video_url": url,
                                "url_path_device_id": path_id.upper(),
                                "spreadsheet_device_value": (row.get("设备号") or "").strip(),
                                "url_verification": "path_order_and_filename_match_external_order",
                            })
                            counts["recovered_orders"] += 1
                        else:
                            layout = "videos_path_order_mismatch"
                        break
            url_layouts[layout] += 1
            if len(examples[layout]) < 8:
                examples[layout].append({"row": row_number, "order": order, "url_path": parsed_url.path[:180]})

            review_start = parse_time(row.get("审核开始时间") or "")
            review_end = parse_time(row.get("审核结束时间") or "")
            transaction_time = order_time(order)
            if review_start and review_end:
                review_durations.append((review_end - review_start).total_seconds() / 60)
            if transaction_time and review_start:
                band = min(3, int((row_number - 2) / 40683))
                start_deltas[f"band_{band + 1}"].append((review_start - transaction_time).total_seconds() / 60)

    time_summary = {}
    for name, values in start_deltas.items():
        time_summary[name] = {
            "count": len(values),
            "negative_pct": round(100 * sum(v < 0 for v in values) / len(values), 2),
            "within_0_to_60_min_pct": round(100 * sum(0 <= v <= 60 for v in values) / len(values), 2),
            "median_delta_min": quantile(values, 0.5),
            "p10_delta_min": quantile(values, 0.1),
            "p90_delta_min": quantile(values, 0.9),
        }
    report = {
        "counts": dict(counts), "url_layouts": dict(url_layouts),
        "url_domains_top10": domains.most_common(10),
        "url_layout_examples": dict(examples),
        "order_to_review_start_time_audit": time_summary,
        "review_duration_min": {
            "count": len(review_durations),
            "negative_count": sum(value < 0 for value in review_durations),
            "median": quantile(review_durations, 0.5),
            "p90": quantile(review_durations, 0.9),
        },
        "recovered_csv": str(output_csv),
        "caveat": "URL path identifier is unverified as physical cabinet; spreadsheet device and review time columns must not be joined to order/video rows without source repair.",
    }
    report_path = args.output_dir / "recovery_summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"counts": report["counts"], "url_layouts": report["url_layouts"], "order_to_review_start_time_audit": report["order_to_review_start_time_audit"], "review_duration_min": report["review_duration_min"], "recovered_csv": str(output_csv), "report": str(report_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
