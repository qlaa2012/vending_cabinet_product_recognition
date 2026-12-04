import random
import re
import shutil
from collections import Counter
from pathlib import Path
from .common import read_csv, write_csv, write_json, read_json, imwrite, load_boxes

FRAME_FIELDS = ["image","session_id","camera","video","frame_index","time_ms","width","height"]
REVIEW_FIELDS = ["image","status"]
ATTR_FIELDS = ["image","box_index","occlusion","region"]
SEGMENT_FIELDS = ["video","hand_id","start_ms","end_ms","visibility","region","notes"]

def inspect_videos(video_dir, output):
    import cv2
    rows = []
    for path in sorted(Path(video_dir).glob("*.mp4")):
        m = re.fullmatch(r"(.+)_(main|deputy)", path.stem)
        if not m:
            raise ValueError("Expected <transaction>_main/deputy.mp4: " + path.name)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError("Cannot open video: " + str(path))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        cap.release()
        if not ok or fps <= 0 or frames <= 0:
            raise ValueError("Invalid/empty video: " + str(path))
        height, width = frame.shape[:2]
        rows.append(dict(session_id=m[1],camera=m[2],video=str(path.resolve()),
                         fps=fps,frame_count=frames,duration_s=frames/fps,
                         width=width,height=height))
    if not rows:
        raise ValueError("No MP4 files found")
    write_csv(output, rows, list(rows[0]))
    views = Counter(r["session_id"] for r in rows)
    print("Videos:",len(rows),"transactions:",len(views),"paired:",sum(v==2 for v in views.values()))
    return rows

def extract(video_dir, output_dir, sample_fps):
    import cv2
    if sample_fps <= 0:
        raise ValueError("--sample-fps must be positive")
    root = Path(output_dir)
    # Prevent changing reviewed frame IDs and destroying annotations.
    if (root/"frames.csv").exists():
        raise ValueError("frames.csv exists; use a new output folder instead of overwriting")
    videos = inspect_videos(video_dir, root/"videos.csv")
    rows = []
    for info in videos:
        cap = cv2.VideoCapture(info["video"])
        frame_index, next_time = 0, 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = frame_index/info["fps"]
            if ts + 1e-9 >= next_time:
                image = "%s_%s_f%06d.jpg" % (info["session_id"],info["camera"],frame_index)
                h,w = frame.shape[:2]
                imwrite(root/"images"/image,frame)
                rows.append(dict(image=image,session_id=info["session_id"],camera=info["camera"],
                                 video=info["video"],frame_index=frame_index,
                                 time_ms=round(ts*1000,3),width=w,height=h))
                next_time += 1/sample_fps
                next_time = max(next_time, ts)
            frame_index += 1
        cap.release()
        print(Path(info["video"]).name, "decoded",frame_index,"frames")
    (root/"labels").mkdir(parents=True,exist_ok=True)
    write_csv(root/"frames.csv",rows,FRAME_FIELDS)
    write_csv(root/"review.csv",[dict(image=r["image"],status="pending") for r in rows],REVIEW_FIELDS)
    write_csv(root/"attributes.csv",[],ATTR_FIELDS)
    write_csv(root/"occlusion_segments.csv",[],SEGMENT_FIELDS)
    print("Extracted",len(rows),"frames. Empty labels are NOT created for unreviewed images.")

def grouped_split(session_ids, seed=42, train_ratio=0.7, val_ratio=0.15):
    ids = sorted(set(session_ids))
    if len(ids) < 3:
        raise ValueError("At least 3 transactions are required for train/val/test")
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio+val_ratio >= 1:
        raise ValueError("Invalid split ratios")
    random.Random(seed).shuffle(ids)
    n_train = min(len(ids)-2,max(1,int(len(ids)*train_ratio)))
    n_val = min(len(ids)-n_train-1,max(1,int(len(ids)*val_ratio)))
    return {s:"train" if i<n_train else "val" if i<n_train+n_val else "test"
            for i,s in enumerate(ids)}

def build_dataset(source_dir, output_dir, seed):
    import yaml
    root, dest = Path(source_dir),Path(output_dir)
    if dest.exists():
        raise ValueError("Dataset output already exists; choose a new directory")
    frames = read_csv(root/"frames.csv")
    reviews = {r["image"]:r["status"] for r in read_csv(root/"review.csv")}
    if len(reviews) != len(frames) or any(reviews.get(r["image"]) not in ("annotated","empty") for r in frames):
        raise ValueError("Review ALL sampled frames first; status must be annotated or empty")
    attrs = {(r["image"],int(r["box_index"])):r for r in read_csv(root/"attributes.csv")}
    assignments = grouped_split([r["session_id"] for r in frames],seed)
    validated = []
    for row in frames:
        image = row["image"]
        label = root/"labels"/(Path(image).stem+".txt")
        if not (root/"images"/image).exists() or not label.exists():
            raise ValueError("Missing image/explicit reviewed label: " + image)
        boxes = load_boxes(label,int(row["width"]),int(row["height"]))
        if (reviews[image]=="empty") != (len(boxes)==0):
            raise ValueError("Review status and box count disagree: " + image)
        for i,box in enumerate(boxes):
            a = attrs.get((image,i),{})
            box.update(region=a.get("region","unknown"),occlusion=a.get("occlusion","unknown"))
            if box["region"] not in ("Z_shelf","Z_trans","Z_out","unknown"):
                raise ValueError("Invalid region annotation")
            if box["occlusion"] not in ("none","partial","heavy","unknown"):
                raise ValueError("Invalid occlusion annotation")
        validated.append((row,label,boxes))
    records = []
    for row,label,boxes in validated:
        split = assignments[row["session_id"]]
        for sub in ("images","labels"):
            (dest/sub/split).mkdir(parents=True,exist_ok=True)
        shutil.copy2(root/"images"/row["image"],dest/"images"/split/row["image"])
        shutil.copy2(label,dest/"labels"/split/label.name)
        records.append(dict(row,split=split,boxes=boxes))
    write_json(dest/"ground_truth.json",records)
    write_json(dest/"split_sessions.json",assignments)
    config = dict(path=dest.resolve().as_posix(),train="images/train",val="images/val",
                  test="images/test",names={0:"hand"})
    (dest/"dataset.yaml").write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding="utf-8")
    print("Images:",dict(Counter(r["split"] for r in records)))
    print("Transactions:",dict(Counter(assignments.values())))
    print("Dataset:",dest/"dataset.yaml")

def check_external_dataset(data_path,output=None):
    """Read-only validation of an existing YOLO hand dataset. No downloads/relabeling."""
    from ultralytics.data.utils import check_det_dataset
    from .common import load_boxes
    config=check_det_dataset(str(Path(data_path).resolve()),autodownload=False)
    if list(config["names"].values())!=["hand"]:
        raise ValueError("Expected exactly one class named hand. Map/convert external class labels explicitly first.")
    report={"data":str(Path(data_path).resolve()),"splits":{}}
    for split in ("train","val","test"):
        entries=config.get(split)
        if not entries:
            continue
        entries=entries if isinstance(entries,list) else [entries]
        images=[]
        for entry in entries:
            path=Path(entry)
            if path.is_dir():
                images.extend(p for p in path.rglob("*") if p.suffix.lower() in (".jpg",".jpeg",".png",".bmp",".webp"))
            elif path.is_file() and path.suffix.lower()==".txt":
                for line in path.read_text(encoding="utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    candidate=Path(line.strip())
                    if not candidate.is_absolute():
                        candidate=path.parent/candidate
                    images.append(candidate)
            else:
                raise ValueError("Unsupported/missing image source: "+str(path))
        if not images:
            raise ValueError("No images in split: "+split)
        missing_labels=empty_labels=instances=0
        for image in images:
            if not image.exists():
                raise ValueError("Missing image: "+str(image))
            parts=list(image.parts)
            # Match Ultralytics' last /images/ to /labels/ conversion.
            indices=[i for i,v in enumerate(parts) if v=="images"]
            if not indices:
                raise ValueError("Use a standard images/ and labels/ YOLO layout: "+str(image))
            parts[indices[-1]]="labels"
            label=Path(*parts).with_suffix(".txt")
            if not label.exists():
                missing_labels+=1
                continue
            # Normalized boxes can be checked on a unit canvas without image decoding.
            boxes=load_boxes(label,1,1)
            instances+=len(boxes)
            empty_labels+=int(not boxes)
        report["splits"][split]={"images":len(images),"instances":instances,
                                "explicit_empty_labels":empty_labels,"missing_labels":missing_labels}
    # Missing labels could be legitimate background images; never silently decide their meaning.
    if output:
        write_json(output,report)
    print(report)
    if any(r["missing_labels"] for r in report["splits"].values()):
        raise ValueError("Some labels are missing. Confirm background semantics before training; no labels were generated.")
    return report
