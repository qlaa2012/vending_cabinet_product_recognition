import csv
import json
from pathlib import Path

REGIONS = ("Z_shelf", "Z_trans", "Z_out")
OCCLUSIONS = ("none", "partial", "heavy", "unknown")

def read_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def imread(path):
    import cv2
    import numpy as np
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode image: " + str(path))
    return image

def imwrite(path, image):
    import cv2
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError("Cannot encode image: " + str(path))
    buf.tofile(str(path))

def labels_from_boxes(boxes, width, height):
    lines = []
    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Invalid hand bounding box")
        lines.append("0 %.8f %.8f %.8f %.8f" % (
            (x1+x2)/2/width, (y1+y2)/2/height, (x2-x1)/width, (y2-y1)/height))
    return "\n".join(lines) + ("\n" if lines else "")

def load_boxes(label_path, width, height):
    boxes = []
    for line in Path(label_path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5 or parts[0] != "0":
            raise ValueError("Expected single-class YOLO labels: " + str(label_path))
        cx, cy, bw, bh = map(float, parts[1:])
        if not all(0 <= v <= 1 for v in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
            raise ValueError("Invalid normalized label: " + str(label_path))
        b = [(cx-bw/2)*width, (cy-bh/2)*height, (cx+bw/2)*width, (cy+bh/2)*height]
        if b[0] < -0.01 or b[1] < -0.01 or b[2] > width+0.01 or b[3] > height+0.01:
            raise ValueError("Bounding box outside image: " + str(label_path))
        boxes.append({"bbox": [max(0,b[0]),max(0,b[1]),min(width,b[2]),min(height,b[3])],
                      "region": "unknown", "occlusion": "unknown"})
    return boxes

def point_region(point, config, image_size):
    import cv2
    import numpy as np
    if config is None or point is None:
        return "unknown"
    if config.get("coordinate_system") != "normalized":
        raise ValueError("Region configuration must use normalized coordinates")
    width, height = image_size
    p = (float(point[0])/width, float(point[1])/height)
    matches = []
    for name, polygon in config.get("polygons", {}).items():
        if name not in REGIONS or len(polygon) < 3:
            raise ValueError("Invalid region polygon: " + name)
        result = cv2.pointPolygonTest(np.asarray(polygon, dtype=np.float32), p, False)
        # Points on edges, in overlaps or in uncovered areas stay unknown.
        if result == 0:
            return "unknown"
        if result > 0:
            matches.append(name)
    return matches[0] if len(matches) == 1 else "unknown"

def box_center(box):
    x1, y1, x2, y2 = box
    return [(x1+x2)/2, (y1+y2)/2]

def iou(a, b):
    iw = max(0, min(a[2],b[2])-max(a[0],b[0]))
    ih = max(0, min(a[3],b[3])-max(a[1],b[1]))
    inter = iw*ih
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/union if union > 0 else 0.0

def match_boxes(gt, pred, threshold=0.5):
    pairs = sorted(((iou(g["bbox"],p["bbox"]),i,j)
                    for i,g in enumerate(gt) for j,p in enumerate(pred)), reverse=True)
    used_g, used_p, matched = set(), set(), []
    for overlap,i,j in pairs:
        if overlap < threshold:
            break
        if i not in used_g and j not in used_p:
            matched.append((i,j,overlap))
            used_g.add(i)
            used_p.add(j)
    return matched
