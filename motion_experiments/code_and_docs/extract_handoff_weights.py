"""Extract audited motion-model weights and training records without overwriting files."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output directory already exists')
    args.output.mkdir(parents=True)
    extracted = []
    with zipfile.ZipFile(args.archive) as archive:
        for member in archive.infolist():
            name = member.filename
            if not (name.startswith('weights/') or name.startswith('training/')
                    or name == 'code/train_full_midfusion.py' or name == 'code/motion_fusion_model.py'
                    or name == 'README_PACKAGE.txt'):
                continue
            pure = Path(name)
            if pure.is_absolute() or '..' in pure.parts or member.is_dir():
                raise ValueError(f'Unsafe member: {name}')
            target = args.output / pure
            target.parent.mkdir(parents=True, exist_ok=True)
            sha = hashlib.sha256()
            with archive.open(member) as source, target.open('xb') as destination:
                while block := source.read(1024 * 1024):
                    destination.write(block)
                    sha.update(block)
            extracted.append({'path':name,'bytes':member.file_size,'sha256':sha.hexdigest()})
    (args.output/'EXTRACT_MANIFEST.json').write_text(
        json.dumps({'archive':str(args.archive.resolve()),'files':extracted},indent=2)+chr(10),
        encoding='utf-8')
    print(json.dumps({'output':str(args.output.resolve()),'files':len(extracted),
                      'weight_files':sum(x['path'].startswith('weights/') for x in extracted),
                      'bytes':sum(x['bytes'] for x in extracted)},ensure_ascii=False))


if __name__ == '__main__':
    main()
