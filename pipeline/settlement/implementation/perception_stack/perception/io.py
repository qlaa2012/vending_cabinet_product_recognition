"""Small portable file/region helpers; no annotation-system dependency."""
from pathlib import Path
import csv, hashlib, json
import cv2
import numpy as np

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write_json(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def load_priors(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    mapping={r['sku_code']:r for r in rows}
    if len(mapping)!=len(rows) or any(r['review_status']!='confirmed' for r in rows):
        raise ValueError('Shape table requires unique confirmed SKU rows')
    return mapping

def roi_polygons(path: Path, width: int, height: int) -> list[np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    src_w = int(data["imageWidth"])
    src_h = int(data["imageHeight"])
    if src_w <= 0 or src_h <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions in {path}")
    aspect_diff = abs(width / height - src_w / src_h) / (src_w / src_h)
    if aspect_diff > 0.01:
        raise ValueError(f"ROI aspect ratio differs from video by {aspect_diff:.1%}: {path}")
    polygons = []
    for shape in data.get("shapes", []):
        if shape.get("label") not in {"container", "exclude"}:
            continue
        points = np.asarray(shape.get("points", []), dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            raise ValueError(f"Invalid ROI polygon in {path}")
        points[:, 0] *= width / src_w
        points[:, 1] *= height / src_h
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        polygons.append(np.rint(points).astype(np.int32))
    if not polygons:
        raise ValueError(f"No container/exclude polygon in {path}")
    return polygons

def write_jpeg(path: Path, frame: np.ndarray, quality: int = 95) -> None:
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))

def read_image(path: Path) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"Could not decode {path}")
    return frame
def region(box,polygons,margin_px):
    x=(box[0]+box[2])/2; y=(box[1]+box[3])/2
    d=max(cv2.pointPolygonTest(p,(float(x),float(y)),True) for p in polygons)
    return ('cabinet_zone' if d>=0 else 'outside_cabinet_zone'),abs(d)<=margin_px,float(d)
