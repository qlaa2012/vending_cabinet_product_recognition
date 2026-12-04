"""Audit XLSX-to-CSV fidelity and row-level order/video/device consistency.

The script never downloads videos or modifies source files. Its JSON report
contains counts and a small number of order-ID examples, without raw URLs.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import openpyxl


def text_value(value: object) -> str:
    return "" if value is None else str(value)


def url_fields(url: str) -> tuple[str, str, str]:
    parts = urlparse(url).path.strip("/").split("/")
    filename = parts[-1] if parts else ""
    stem = filename.rsplit(".", 1)[0] if "." in filename else ""
    for suffix in ("_main", "_deputy"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    for i, part in enumerate(parts):
        if part == "videos" and len(parts) >= i + 4:
            return parts[i + 1].upper(), parts[i + 2], stem
    return "", "", stem


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    workbook = openpyxl.load_workbook(args.xlsx, read_only=True, data_only=True)
    if len(workbook.worksheets) != 1:
        raise ValueError(f"Expected one worksheet, got {workbook.sheetnames}")
    sheet = workbook.active
    xl_rows = sheet.iter_rows()
    xl_header = [text_value(cell.value) for cell in next(xl_rows)]
    key_indexes = {"order": 0, "url": 1, "reason": 2, "answer": 3, "device": 6}
    compare_mismatch = Counter()
    compare_examples = {}
    cell_types = {"order": Counter(), "device": Counter()}
    blank_patterns = Counter()
    presence_patterns = Counter()
    presence_examples = {}
    counts = Counter()
    path_ids = []
    sheet_ids = []
    examples = []
    nonstandard_url_examples = []
    order_ids = Counter()
    urls = Counter()

    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        csv_header = next(reader)
        if xl_header != csv_header:
            raise ValueError(f"Header mismatch: XLSX={xl_header!r}, CSV={csv_header!r}")
        for row_num, pair in enumerate(itertools.zip_longest(xl_rows, reader), 2):
            xl_cells, csv_values = pair
            if xl_cells is None or csv_values is None:
                counts["row_count_mismatch"] += 1
                continue
            counts["total_rows"] += 1
            if len(csv_values) != 7:
                counts["csv_wrong_column_count"] += 1
                continue
            for name, index in key_indexes.items():
                xl_value = text_value(xl_cells[index].value)
                csv_value = csv_values[index]
                if xl_value != csv_value:
                    compare_mismatch[name] += 1
                    compare_examples.setdefault(name, []).append({"row": row_num, "xlsx": xl_value[:100], "csv": csv_value[:100]})
                    compare_examples[name] = compare_examples[name][:5]
            cell_types["order"][xl_cells[0].data_type] += 1
            cell_types["device"][xl_cells[6].data_type] += 1
            presence = "".join("1" if value.strip() else "0" for value in csv_values)
            presence_patterns[presence] += 1
            presence_examples.setdefault(presence, [])
            if len(presence_examples[presence]) < 5:
                presence_examples[presence].append({"row": row_num, "order": csv_values[0][:50], "device": csv_values[6][:50]})
            order, url, reason, answer, start, end, device = (value.strip() for value in csv_values)
            if not order:
                if not any(csv_values):
                    blank_patterns["fully_blank"] += 1
                else:
                    blank_patterns["order_blank_but_other_fields_present"] += 1
                path_ids.append("")
                sheet_ids.append(device.upper())
                continue
            counts["orders_with_id"] += 1
            order_ids[order] += 1
            if url:
                counts["orders_with_url"] += 1
                urls[url] += 1
            if device:
                counts["orders_with_device"] += 1
            if answer:
                counts["orders_with_answer"] += 1
                try:
                    parsed = json.loads(answer.replace("，", ","))
                    if not isinstance(parsed, list):
                        counts["answer_not_list"] += 1
                except json.JSONDecodeError:
                    counts["answer_parse_error"] += 1
            if start:
                counts["orders_with_start"] += 1
            if end:
                counts["orders_with_end"] += 1
            if reason:
                counts["orders_with_abnormal_reason"] += 1
            path_id, url_order_dir, url_video_stem = url_fields(url)
            path_ids.append(path_id)
            sheet_ids.append(device.upper())
            if ".mp4" in url.lower():
                counts["mp4_urls"] += 1
                if url_video_stem:
                    counts["mp4_with_video_stem"] += 1
                    counts["mp4_stem_matches_order"] += int(url_video_stem == order)
                if url_order_dir:
                    counts["mp4_with_order_dir"] += 1
                    counts["mp4_order_dir_matches_order"] += int(url_order_dir == order)
                    counts["mp4_order_dir_matches_stem"] += int(url_order_dir == url_video_stem)
                if (not url_order_dir or url_order_dir != order) and len(nonstandard_url_examples) < 25:
                    nonstandard_url_examples.append({"row": row_num, "order": order, "path_device": path_id, "url_order_dir": url_order_dir, "video_stem": url_video_stem, "url_path": urlparse(url).path[:180]})
            if path_id:
                counts["urls_with_path_device"] += 1
                if device:
                    counts["path_device_matches_sheet_device"] += int(path_id == device.upper())
                    if path_id != device.upper() and len(examples) < 20:
                        examples.append({"row": row_num, "order": order, "sheet_device": device, "url_path_device": path_id, "url_order_dir": url_order_dir})
    workbook.close()
    counts["duplicate_order_ids"] = sum(n > 1 for n in order_ids.values())
    counts["duplicate_urls"] = sum(n > 1 for n in urls.values())

    lag_scores = []
    for lag in range(-20, 21):
        numerator = denominator = 0
        for index, path_id in enumerate(path_ids):
            shifted = index + lag
            if path_id and 0 <= shifted < len(sheet_ids) and sheet_ids[shifted]:
                denominator += 1
                numerator += int(path_id == sheet_ids[shifted])
        lag_scores.append({"lag": lag, "matches": numerator, "comparisons": denominator})
    lag_scores.sort(key=lambda item: item["matches"], reverse=True)
    report = {
        "source_xlsx": str(args.xlsx), "source_csv": str(args.csv),
        "counts": dict(counts), "xlsx_csv_key_column_mismatches": dict(compare_mismatch),
        "xlsx_csv_mismatch_examples": compare_examples,
        "xlsx_cell_types": {key: dict(value) for key, value in cell_types.items()},
        "blank_row_patterns": dict(blank_patterns),
        "column_presence_patterns": dict(presence_patterns),
        "column_presence_examples": presence_examples,
        "nonstandard_url_examples": nonstandard_url_examples,
        "device_mismatch_examples": examples,
        "fixed_row_lag_top5": lag_scores[:5],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"counts": report["counts"], "xlsx_csv_key_column_mismatches": report["xlsx_csv_key_column_mismatches"], "xlsx_cell_types": report["xlsx_cell_types"], "blank_row_patterns": report["blank_row_patterns"], "column_presence_patterns": report["column_presence_patterns"], "fixed_row_lag_top5": report["fixed_row_lag_top5"], "output": str(args.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
