import argparse
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description="Cabinet instance-hand training and evaluation")
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("doctor",help="Inspect current Python, packages and CUDA")
    p.add_argument("--output")
    p=sub.add_parser("inspect",help="Create video metadata manifest")
    p.add_argument("--video-dir",required=True)
    p.add_argument("--output",default="data/videos.csv")
    p=sub.add_parser("extract",help="Sample frames for instance annotations")
    p.add_argument("--video-dir",required=True)
    p.add_argument("--output",default="data/annotations")
    p.add_argument("--sample-fps",type=float,default=2)
    p=sub.add_parser("annotate",help="Interactive hand boxes, occlusion and region labels")
    p.add_argument("--source",default="data/annotations")
    p.add_argument("--pending-only",action="store_true")
    p=sub.add_parser("draw-regions",help="Manually draw per-camera region polygons")
    p.add_argument("--video",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--time",type=float,default=0)
    p=sub.add_parser("build-dataset",help="Validate reviewed annotations and split by transaction")
    p.add_argument("--source",default="data/annotations")
    p.add_argument("--output",default="data/dataset")
    p.add_argument("--seed",type=int,default=42)
    p=sub.add_parser("check-dataset",help="Read-only checks of an external YOLO hand dataset")
    p.add_argument("--data",required=True)
    p.add_argument("--output",default="runs/dataset_check.json")
    p=sub.add_parser("fetch-mediapipe",help="Download official pretrained Hand Landmarker")
    p.add_argument("--output",default="weights/hand_landmarker.task")
    p=sub.add_parser("train",help="Fine-tune YOLO11n to detect hands")
    p.add_argument("--config",default="configs/train_debug.yaml")
    p.add_argument("--data",default="data/dataset/dataset.yaml")
    p.add_argument("--device")
    p.add_argument("--batch",type=int)
    p.add_argument("--epochs",type=int)
    p.add_argument("--model")
    p=sub.add_parser("validate",help="Ultralytics detection AP on held-out data")
    p.add_argument("--weights",required=True)
    p.add_argument("--data",default="data/dataset/dataset.yaml")
    p.add_argument("--split",choices=("val","test"),default="test")
    p.add_argument("--device",default="0")
    p.add_argument("--imgsz",type=int,default=640)
    for command in ("infer-video","evaluate"):
        p=sub.add_parser(command)
        p.add_argument("--backend",choices=("mediapipe","yolo"),required=True)
        p.add_argument("--weights",required=True)
        p.add_argument("--conf",type=float,default=0.5)
        p.add_argument("--device",default="0")
        p.add_argument("--imgsz",type=int,default=640)
        p.add_argument("--max-hands",type=int,default=4)
        p.add_argument("--anchor",choices=("bbox_center","wrist","palm"),default="bbox_center")
        if command=="infer-video":
            p.add_argument("--video",required=True)
            p.add_argument("--regions")
            p.add_argument("--output",required=True)
            p.add_argument("--overlay")
            p.add_argument("--max-frames",type=int,default=0)
        else:
            p.add_argument("--dataset",default="data/dataset")
            p.add_argument("--split",choices=("val","test"),default="test")
            p.add_argument("--regions-dir")
            p.add_argument("--iou",type=float,default=0.5)
            p.add_argument("--output",required=True)
    args=parser.parse_args()
    if args.command=="doctor":
        from .pipeline import doctor
        doctor(args.output)
    elif args.command=="inspect":
        from .data import inspect_videos
        inspect_videos(args.video_dir,args.output)
    elif args.command=="extract":
        from .data import extract
        extract(args.video_dir,args.output,args.sample_fps)
    elif args.command=="annotate":
        from .gui import annotate
        annotate(args.source,args.pending_only)
    elif args.command=="draw-regions":
        from .gui import draw_regions
        draw_regions(args.video,args.output,args.time)
    elif args.command=="build-dataset":
        from .data import build_dataset
        build_dataset(args.source,args.output,args.seed)
    elif args.command=="check-dataset":
        from .data import check_external_dataset
        check_external_dataset(args.data,args.output)
    elif args.command=="fetch-mediapipe":
        from .models import fetch_mediapipe
        fetch_mediapipe(args.output)
    elif args.command=="train":
        from .pipeline import train
        train(args.config,args.data,{k:getattr(args,k) for k in ("device","batch","epochs","model")})
    elif args.command=="validate":
        from ultralytics import YOLO
        model=YOLO(args.weights)
        if list(model.names.values())!=["hand"]:
            raise ValueError("Validate requires a single-class hand checkpoint")
        model.val(data=args.data,split=args.split,device=args.device,imgsz=args.imgsz,
                  workers=0,project="runs/val")
    else:
        if not 0<=args.conf<=1:
            parser.error("--conf must be in [0,1]")
        if args.backend=="yolo" and args.anchor!="bbox_center":
            parser.error("YOLO box detection has no wrist/palm landmarks; use bbox_center")
        if getattr(args,"max_frames",0)<0:
            parser.error("--max-frames must be nonnegative")
        if getattr(args,"iou",0.5)<=0 or getattr(args,"iou",0.5)>1:
            parser.error("--iou must be in (0,1]")
        from .pipeline import infer_video,evaluate_dataset
        if args.command=="infer-video":
            infer_video(args)
        else:
            evaluate_dataset(args)

if __name__=="__main__":
    main()
