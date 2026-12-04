import json
import time
from pathlib import Path
from .common import read_json,write_json,imread,point_region
from .models import make_detector
from .evaluate import evaluate_records

def assign_regions(detections,config,width,height,anchor):
    for d in detections:
        point=d.get(anchor)
        d["region"]=point_region(point,config,(width,height))
        d["anchor"]=anchor
    return detections

def infer_video(args):
    import cv2
    video=Path(args.video)
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("Cannot open video: "+str(video))
    fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0:
        raise ValueError("Video has no valid FPS")
    config=read_json(args.regions) if args.regions else None
    detector=make_detector(args.backend,args.weights,args.conf,args.device,args.imgsz,args.max_hands,True)
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    writer=None
    frame_index=0
    times=[]
    wall_start=time.perf_counter()
    try:
        with output.open("w",encoding="utf-8") as f:
            while True:
                ok,frame=cap.read()
                if not ok:
                    break
                if args.max_frames and frame_index>=args.max_frames:
                    break
                h,w=frame.shape[:2]
                timestamp_ms=round(frame_index/fps*1000,3)
                start=time.perf_counter()
                detections=detector.predict(frame,timestamp_ms)
                elapsed=(time.perf_counter()-start)*1000
                times.append(elapsed)
                assign_regions(detections,config,w,h,args.anchor)
                f.write(json.dumps(dict(video=video.name,frame_index=frame_index,time_ms=timestamp_ms,
                                        width=w,height=h,inference_ms=elapsed,detections=detections),
                                   ensure_ascii=False)+"\n")
                if args.overlay:
                    if writer is None:
                        overlay=Path(args.overlay)
                        overlay.parent.mkdir(parents=True,exist_ok=True)
                        writer=cv2.VideoWriter(str(overlay),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
                        if not writer.isOpened():
                            raise ValueError("Cannot create overlay video")
                    for d in detections:
                        x1,y1,x2,y2=map(int,d["bbox"])
                        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
                        cv2.putText(frame,d["region"],(x1,max(20,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
                        p=d.get(args.anchor)
                        if p is not None:
                            cv2.circle(frame,tuple(map(int,p)),4,(0,0,255),-1)
                    writer.write(frame)
                frame_index+=1
    finally:
        cap.release()
        detector.close()
        if writer:
            writer.release()
    import numpy as np
    wall=time.perf_counter()-wall_start
    # Exclude first frame for a separate steady-state measure.
    steady=times[1:]
    report=dict(frames=frame_index,backend=args.backend,anchor=args.anchor,source_fps=fps,
                cold_start_ms=times[0] if times else None,
                steady_mean_ms=float(np.mean(steady)) if steady else None,
                steady_p95_ms=float(np.percentile(steady,95)) if steady else None,
                wall_s=wall,pipeline_fps=frame_index/wall if wall else None,
                note="Model loading excluded; decoding and output included in pipeline FPS. MediaPipe runs on CPU.")
    write_json(output.with_suffix(".speed.json"),report)
    print(json.dumps(report,ensure_ascii=False,indent=2))

def evaluate_dataset(args):
    truth=[r for r in read_json(Path(args.dataset)/"ground_truth.json") if r["split"]==args.split]
    if not truth:
        raise ValueError("No images in selected split")
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    detector=make_detector(args.backend,args.weights,args.conf,args.device,args.imgsz,args.max_hands,False)
    predictions=[]
    times=[]
    configs={}
    try:
        for row in truth:
            image=imread(Path(args.dataset)/"images"/args.split/row["image"])
            start=time.perf_counter()
            detections=detector.predict(image)
            times.append((time.perf_counter()-start)*1000)
            video_id=Path(row["video"]).stem
            if video_id not in configs:
                path=Path(args.regions_dir)/(video_id+".json") if args.regions_dir else None
                configs[video_id]=read_json(path) if path and path.exists() else None
            h,w=image.shape[:2]
            assign_regions(detections,configs[video_id],w,h,args.anchor)
            predictions.append(dict(image=row["image"],detections=detections))
    finally:
        detector.close()
    metrics,errors=evaluate_records(truth,predictions,args.iou)
    import numpy as np
    metrics.update(backend=args.backend,anchor=args.anchor,conf=args.conf,split=args.split,
                   mean_inference_ms=float(np.mean(times)),
                   note="Independent image evaluation. Use infer-video for sequential tracking and video speed.")
    write_json(output/"metrics.json",metrics)
    write_json(output/"errors.json",errors)
    write_json(output/"predictions.json",predictions)
    print(json.dumps(metrics,ensure_ascii=False,indent=2))

def train(config_path,dataset_path,overrides):
    import yaml
    from ultralytics import YOLO
    from .common import read_csv
    config=yaml.safe_load(Path(config_path).read_text(encoding="utf-8-sig"))
    if not isinstance(config,dict):
        raise ValueError("Training configuration must be a mapping")
    dataset_path=Path(dataset_path).resolve()
    if not dataset_path.exists():
        raise FileNotFoundError("Prepare and review labels, then run build-dataset")
    for name,value in overrides.items():
        if value is not None:
            config[name]=value
    config.setdefault("workers",0)
    model=config.pop("model","yolo11n.pt")
    # Fixed initialization, then all layers adapt to the hand class.
    YOLO(model).train(data=str(dataset_path),**config)

def doctor(output=None):
    import sys
    import importlib.metadata as metadata
    import importlib.util
    packages={}
    for name in ("torch","torchvision","numpy","opencv-python","opencv-contrib-python","ultralytics","mediapipe","PyYAML"):
        try:
            packages[name]=metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name]=None
    report=dict(python=sys.version,executable=sys.executable,packages=packages)
    if importlib.util.find_spec("torch"):
        import torch
        report.update(cuda_available=torch.cuda.is_available(),torch_cuda=torch.version.cuda)
        if torch.cuda.is_available():
            report.update(gpu=torch.cuda.get_device_name(0),
                          vram_gb=round(torch.cuda.get_device_properties(0).total_memory/1024**3,2))
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if output:
        write_json(output,report)
