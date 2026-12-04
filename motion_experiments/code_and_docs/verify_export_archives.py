"""Compare existing transfer ZIP members with the local exported snapshots."""
from __future__ import annotations

import argparse
import json
import zlib
import zipfile
from pathlib import Path


def check(archive: Path, root: Path, mapping=None, images_labels_only=False):
    missing, changed = [], []
    count = 0
    bytes_checked = 0
    with zipfile.ZipFile(archive) as package:
        for entry in package.infolist():
            if entry.is_dir():
                continue
            if mapping:
                prefix, destination = mapping
                if not entry.filename.startswith(prefix + "/"):
                    continue
                relative = entry.filename[len(prefix) + 1:]
                if images_labels_only and not relative.startswith(("images/", "labels/")):
                    continue
                local = destination / relative
            else:
                local = root / entry.filename
            if not local.is_file():
                missing.append(entry.filename)
                continue
            size = local.stat().st_size
            if size != entry.file_size:
                changed.append({"file": entry.filename, "reason": "size", "zip": entry.file_size, "local": size})
                continue
            crc = 0
            with local.open("rb") as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    crc = zlib.crc32(block, crc)
            if crc != entry.CRC:
                changed.append({"file": entry.filename, "reason": "crc32"})
            count += 1
            bytes_checked += size
    return {"archive": str(archive.resolve()), "checked_files": count,
            "checked_bytes": bytes_checked, "missing": missing, "changed": changed,
            "identical": count > 0 and not missing and not changed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--archive", type=Path, action="append", required=True)
    parser.add_argument("--map-root", help="Map ZIP root to local directory: ZIP_PREFIX=LOCAL_PATH")
    parser.add_argument("--images-labels-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    mapping = None
    if args.map_root:
        prefix, separator, local = args.map_root.partition("=")
        if not separator or not prefix or not local:
            parser.error("--map-root must be ZIP_PREFIX=LOCAL_PATH")
        mapping = (prefix, Path(local).resolve())
    result = {path.name: check(path, args.root, mapping, args.images_labels_only)
              for path in args.archive}
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if not all(row["identical"] for row in result.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
