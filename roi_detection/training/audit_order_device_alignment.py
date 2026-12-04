"""Check whether spreadsheet device IDs align with video URL device IDs."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse


def path_device(url: str) -> str:
    parts = urlparse(url).path.strip("/").split("/")
    for index, part in enumerate(parts[:-1]):
        if part == "videos":
            return parts[index + 1].upper()
    return ""


def family(value: str) -> str:
    for prefix in ("QYK", "SM", "TBN", "YXP", "T"):
        if value.startswith(prefix):
            return prefix
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    path_counts = Counter()
    sheet_counts = Counter()
    path_to_sheet = defaultdict(Counter)
    sheet_to_path = defaultdict(Counter)
    direct = 0
    matches = 0
    examples = []
    with args.csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("外部订单号") or not row.get("视频链接") or not row.get("设备号"):
                continue
            sheet_id = row["设备号"].strip().upper()
            path_id = path_device(row["视频链接"])
            sheet_counts[sheet_id] += 1
            if not path_id:
                continue
            direct += 1
            path_counts[path_id] += 1
            path_to_sheet[path_id][sheet_id] += 1
            sheet_to_path[sheet_id][path_id] += 1
            matches += int(path_id == sheet_id)
            if len(examples) < 10:
                examples.append((row["外部订单号"], sheet_id, path_id))
    print(f"rows_with_path_device={direct} exact_matches={matches} match_rate={matches / direct:.4%}")
    print(f"unique_sheet_devices={len(sheet_counts)} unique_path_devices={len(path_counts)}")
    print("first_10_order_sheet_path:")
    for row in examples:
        print("\t".join(row))
    print("top_10_video_path_devices: path_id orders distinct_sheet_ids most_common_sheet_id/count")
    for path_id, count in path_counts.most_common(10):
        top = path_to_sheet[path_id].most_common(1)[0]
        print(f"{path_id}\t{count}\t{len(path_to_sheet[path_id])}\t{top[0]}/{top[1]}")
    print("top_10_sheet_devices: sheet_id orders distinct_path_ids most_common_path_id/count")
    for sheet_id, count in sheet_counts.most_common(10):
        paths = sheet_to_path[sheet_id]
        top = paths.most_common(1)[0] if paths else ("", 0)
        print(f"{sheet_id}\t{count}\t{len(paths)}\t{top[0]}/{top[1]}")
    print("path_devices_ge20=" + str(sum(count >= 20 for count in path_counts.values())))
    print("path_devices_ge50=" + str(sum(count >= 50 for count in path_counts.values())))
    print("path_devices_ge100=" + str(sum(count >= 100 for count in path_counts.values())))
    for kind in ("QYK", "SM", "TBN", "YXP", "T", "other"):
        ranked = [(device, count) for device, count in path_counts.most_common() if family(device) == kind]
        print(f"path_family={kind} top5={ranked[:5]}")


if __name__ == "__main__":
    main()
