"""Read-only audit of Excel filters, hidden rows, and early device values."""

from __future__ import annotations

import argparse
import csv
import itertools
import re
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse
from xml.etree import ElementTree as ET

import openpyxl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    args = parser.parse_args()

    workbook = openpyxl.load_workbook(args.xlsx, read_only=True, data_only=True)
    print(f"xlsx_sheets={workbook.sheetnames}")
    for sheet in workbook:
        print(f"sheet={sheet.title!r} dimensions={sheet.max_row}x{sheet.max_column}")
        for row_idx, values in enumerate(itertools.islice(sheet.values, 15), 1):
            if row_idx == 1:
                print(f"headers={values[:7]}")
            else:
                print(f"xlsx_row={row_idx} order={values[0]!s} device={values[6]!s}")
        break
    workbook.close()

    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        for row_idx, row in enumerate(itertools.islice(csv.DictReader(f), 14), 2):
            print(f"csv_row={row_idx} order={row.get('外部订单号')} device={row.get('设备号')}")

    with zipfile.ZipFile(args.xlsx) as archive:
        sheet_names = [name for name in archive.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)]
        if not sheet_names:
            return
        sheet_name = sorted(sheet_names)[0]
        hidden = 0
        visible = 0
        visible_row_numbers = []
        filter_columns = []
        filter_values = []
        filter_ref = ""
        with archive.open(sheet_name) as sheet_file:
            for _, element in ET.iterparse(sheet_file, events=("end",)):
                tag = element.tag.rsplit("}", 1)[-1]
                if tag == "row":
                    hidden += int(element.attrib.get("hidden") == "1")
                    visible += int(element.attrib.get("hidden") != "1")
                    if element.attrib.get("hidden") != "1":
                        visible_row_numbers.append(int(element.attrib["r"]))
                elif tag == "filterColumn":
                    filter_columns.append(element.attrib.get("colId"))
                elif tag == "filter":
                    filter_values.append(element.attrib.get("val"))
                elif tag == "autoFilter":
                    filter_ref = element.attrib.get("ref", "")
                element.clear()
        print(f"sheet_xml={sheet_name} visible_rows={visible} hidden_rows={hidden} auto_filter_ref={filter_ref}")
        print(f"filter_columns={filter_columns} filter_values={filter_values[:30]}")

    def path_device(url: str) -> str:
        parts = urlparse(url).path.strip("/").split("/")
        for index, part in enumerate(parts[:-1]):
            if part == "videos":
                return parts[index + 1]
        return ""

    selected = set(visible_row_numbers)
    workbook = openpyxl.load_workbook(args.xlsx, read_only=True, data_only=True)
    sheet = workbook.active
    visible_devices = Counter()
    first_visible = []
    for row_num, values in enumerate(sheet.values, 1):
        if row_num not in selected or row_num == 1 or not values[0]:
            continue
        visible_devices[str(values[6])] += 1
        if len(first_visible) < 12:
            first_visible.append((row_num, str(values[0]), str(values[6]), path_device(str(values[1]))))
    workbook.close()
    print(f"visible_nonempty_devices={visible_devices}")
    for row in first_visible:
        print(f"visible_row={row[0]} order={row[1]} device={row[2]} video_path_device={row[3]}")

    targets = set(filter_values)
    by_device = {device: Counter() for device in targets}
    samples = {device: [] for device in targets}
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            device = (row.get("设备号") or "").strip()
            if device not in targets or not row.get("外部订单号"):
                continue
            path_id = path_device(row.get("视频链接") or "")
            by_device[device][path_id or "<no path device>"] += 1
            if len(samples[device]) < 6:
                samples[device].append((row["外部订单号"], path_id))
    for device in sorted(targets):
        print(f"device={device} video_path_ids={by_device[device].most_common(10)} samples={samples[device]}")


if __name__ == "__main__":
    main()
