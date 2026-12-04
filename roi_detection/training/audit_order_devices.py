"""Summarize the spreadsheet's device-number field (read-only).

Order answers are transaction-level metadata, not frame-level object boxes.
Do not interpret this field as a physical cabinet ID: it conflicts with the
device-like segment in direct video URLs. See audit_order_device_alignment.py.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse


def device_family(device: str) -> str:
    upper = device.upper()
    for prefix in ("QYK", "SM", "TBN", "YXP", "T"):
        if upper.startswith(prefix):
            return prefix
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()

    by_device = defaultdict(lambda: {
        "orders": 0, "skus": set(), "multi": 0, "units": 0,
        "domains": Counter(), "mp4": 0, "main": 0,
        "abnormal": 0, "parse_error": 0, "raw_ids": set(),
    })
    total_rows = valid_rows = 0
    with args.csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            total_rows += 1
            order = (row.get("外部订单号") or "").strip()
            url = (row.get("视频链接") or "").strip()
            raw_device = (row.get("设备号") or "").strip()
            if not (order and url and raw_device):
                continue
            valid_rows += 1
            device = raw_device.upper()
            stats = by_device[device]
            stats["orders"] += 1
            stats["raw_ids"].add(raw_device)
            stats["domains"][urlparse(url).netloc.lower()] += 1
            stats["mp4"] += int(".mp4" in url.lower())
            stats["main"] += int("_main.mp4" in url.lower())
            stats["abnormal"] += int(bool((row.get("异常原因内容") or "").strip()))
            try:
                answer = json.loads((row.get("审单员答案") or "[]").replace("，", ","))
                units = sum(int(item.get("goodsNum") or 0) for item in answer)
                stats["units"] += units
                stats["multi"] += int(units >= 2)
                stats["skus"].update(str(item.get("goodsSourceId")) for item in answer if item.get("goodsSourceId"))
            except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
                stats["parse_error"] += 1

    groups = sorted(by_device.items(), key=lambda pair: (-pair[1]["orders"], pair[0]))
    total = sum(s["orders"] for _, s in groups)
    print("WARNING: 设备号 field is not a verified cabinet ID; do not use this ranking to select cabinets.")
    print(f"total_rows={total_rows} valid_orders={valid_rows} devices_exact_uppercase={len(groups)}")
    direct = sum(s["mp4"] for _, s in groups)
    main = sum(s["main"] for _, s in groups)
    print(f"direct_mp4_orders={direct} direct_mp4_share={direct / total:.4%} main_mp4_orders={main}")
    for threshold in (20, 50, 100):
        subset = [s for _, s in groups if s["mp4"] >= threshold]
        print(f"direct_mp4_ge{threshold}: devices={len(subset)} orders={sum(s['orders'] for s in subset)} mp4={sum(s['mp4'] for s in subset)}")
    families = defaultdict(lambda: [0, 0])
    for device, s in groups:
        family = device_family(device)
        families[family][0] += 1
        families[family][1] += s["orders"]
    print("families=" + ", ".join(f"{name}:{count} devices/{orders} orders" for name, (count, orders) in sorted(families.items(), key=lambda item: -item[1][1])))
    for threshold in (1, 5, 10, 20, 50, 100, 150, 200):
        subset = [s for _, s in groups if s["orders"] >= threshold]
        volume = sum(s["orders"] for s in subset)
        print(f"ge{threshold}: devices={len(subset)} orders={volume} share={volume / total:.4%}")
    for k in (5, 10, 20, 50, 100):
        volume = sum(s["orders"] for _, s in groups[:k])
        print(f"top{k}: orders={volume} share={volume / total:.4%}")
    print("rank\tdevice\tfamily\torders\tunique_goods\tmulti_orders\tmp4\tmain\tabnormal\tparse_errors\ttop_domain\tcase_variants")
    for rank, (device, s) in enumerate(groups[:args.top], 1):
        top_domain = s["domains"].most_common(1)[0][0] if s["domains"] else ""
        print(f"{rank}\t{device}\t{device_family(device)}\t{s['orders']}\t{len(s['skus'])}\t{s['multi']}\t{s['mp4']}\t{s['main']}\t{s['abnormal']}\t{s['parse_error']}\t{top_domain}\t{len(s['raw_ids'])}")


if __name__ == "__main__":
    main()
