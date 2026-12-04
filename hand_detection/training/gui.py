from pathlib import Path
from .common import (read_csv,write_csv,read_json,write_json,imread,load_boxes,
                     labels_from_boxes,REGIONS,OCCLUSIONS)
from .data import REVIEW_FIELDS,ATTR_FIELDS

def annotate(source_dir,pending_only=False):
    import cv2
    root = Path(source_dir)
    all_rows = read_csv(root/"frames.csv")
    reviews = {r["image"]:r["status"] for r in read_csv(root/"review.csv")}
    attrs = {(r["image"],int(r["box_index"])):r for r in read_csv(root/"attributes.csv")}
    rows = [r for r in all_rows if not pending_only or reviews.get(r["image"])=="pending"]
    if not rows:
        print("No frames to annotate")
        return
    title = "Hand annotation | Enter save+next | Tab select | 1/2/3/4 occlusion | A/T/O/U region | Q quit"
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    index = 0
    print("One box per hand; never box an invisible hand or an arm alone.")
    print("Enter: confirm and save (zero boxes = confirmed empty). P: previous, unsaved edits discarded.")
    try:
        while 0<=index<len(rows):
            row = rows[index]
            image = imread(root/"images"/row["image"])
            h,w = image.shape[:2]
            scale = min(1.0,1280/w,760/h)
            label_path = root/"labels"/(Path(row["image"]).stem+".txt")
            boxes = load_boxes(label_path,w,h) if label_path.exists() else []
            for j,b in enumerate(boxes):
                a = attrs.get((row["image"],j),{})
                b.update(occlusion=a.get("occlusion","unknown"),region=a.get("region","unknown"))
            state = {"start":None,"end":None,"selected":len(boxes)-1}
            def mouse(event,x,y,flags,param):
                point = (max(0,min(w,x/scale)),max(0,min(h,y/scale)))
                if event==cv2.EVENT_LBUTTONDOWN:
                    state["start"]=point
                    state["end"]=point
                elif event==cv2.EVENT_MOUSEMOVE and state["start"] is not None:
                    state["end"]=point
                elif event==cv2.EVENT_LBUTTONUP and state["start"] is not None:
                    sx,sy = state["start"]
                    ex,ey = point
                    box = [min(sx,ex),min(sy,ey),max(sx,ex),max(sy,ey)]
                    if box[2]-box[0]>=3 and box[3]-box[1]>=3:
                        boxes.append(dict(bbox=box,occlusion="unknown",region="unknown"))
                        state["selected"]=len(boxes)-1
                    state["start"]=state["end"]=None
            cv2.setMouseCallback(title,mouse)
            while True:
                canvas = cv2.resize(image,(round(w*scale),round(h*scale)))
                for j,b in enumerate(boxes):
                    x1,y1,x2,y2 = [int(v*scale) for v in b["bbox"]]
                    color = (0,255,255) if j==state["selected"] else (0,255,0)
                    cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2)
                    text = "%d %s %s" % (j,b["occlusion"],b["region"])
                    cv2.putText(canvas,text,(x1,max(18,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,1)
                if state["start"] is not None:
                    a = tuple(int(v*scale) for v in state["start"])
                    b = tuple(int(v*scale) for v in state["end"])
                    cv2.rectangle(canvas,a,b,(255,255,0),1)
                cv2.putText(canvas,"%d/%d %s %.3fs [%s]" % (
                    index+1,len(rows),row["camera"],float(row["time_ms"])/1000,reviews[row["image"]]),
                    (10,25),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
                cv2.imshow(title,canvas)
                key = cv2.waitKey(30)&0xff
                if key in (ord("q"),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                    return
                if key in (13,10,ord("s")):
                    label_path.parent.mkdir(parents=True,exist_ok=True)
                    label_path.write_text(labels_from_boxes(boxes,w,h),encoding="utf-8")
                    reviews[row["image"]]="annotated" if boxes else "empty"
                    attrs = {k:v for k,v in attrs.items() if k[0]!=row["image"]}
                    for j,b in enumerate(boxes):
                        attrs[(row["image"],j)]=dict(image=row["image"],box_index=j,
                                                    occlusion=b["occlusion"],region=b["region"])
                    write_csv(root/"review.csv",[dict(image=r["image"],status=reviews[r["image"]])
                                                for r in all_rows],REVIEW_FIELDS)
                    write_csv(root/"attributes.csv",list(attrs.values()),ATTR_FIELDS)
                    index += 1
                    break
                if key==ord("p"):
                    print("Previous frame: unsaved edits discarded")
                    index=max(0,index-1)
                    break
                if key==9 and boxes:
                    state["selected"]=(state["selected"]+1)%len(boxes)
                if key in (8,127,ord("d")) and boxes:
                    boxes.pop(state["selected"])
                    state["selected"]=min(state["selected"],len(boxes)-1)
                selected=state["selected"]
                if 0<=selected<len(boxes):
                    if key in (ord("1"),ord("2"),ord("3"),ord("4")):
                        boxes[selected]["occlusion"]=OCCLUSIONS[key-ord("1")]
                    region_keys={ord("a"):"Z_shelf",ord("t"):"Z_trans",ord("o"):"Z_out",ord("u"):"unknown"}
                    if key in region_keys:
                        boxes[selected]["region"]=region_keys[key]
    finally:
        cv2.destroyAllWindows()

def draw_regions(video_path,output,time_s=0):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Cannot open video")
    cap.set(cv2.CAP_PROP_POS_MSEC,time_s*1000)
    ok,image=cap.read()
    cap.release()
    if not ok:
        raise ValueError("Cannot read the selected time")
    h,w=image.shape[:2]
    scale=min(1.0,1280/w,760/h)
    polygons={}
    active=[]
    idx=0
    title="Regions | Left click vertex | Right undo | Enter commit | S save | Q cancel"
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    def mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            active.append([max(0,min(1,x/scale/w)),max(0,min(1,y/scale/h))])
        if event==cv2.EVENT_RBUTTONDOWN and active:
            active.pop()
    cv2.setMouseCallback(title,mouse)
    import numpy as np
    try:
        while True:
            canvas=cv2.resize(image,(round(w*scale),round(h*scale)))
            for name,points in list(polygons.items())+[("active",active)]:
                pts=np.asarray([[round(x*w*scale),round(y*h*scale)] for x,y in points],dtype=np.int32)
                if len(pts):
                    cv2.polylines(canvas,[pts],name!="active",(0,255,0) if name!="active" else (0,255,255),2)
                    for point in pts:
                        cv2.circle(canvas,tuple(point),4,(0,255,255),-1)
            text="Draw "+REGIONS[idx] if idx<len(REGIONS) else "All polygons ready. S: save"
            cv2.putText(canvas,text,(10,25),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
            cv2.imshow(title,canvas)
            key=cv2.waitKey(30)&0xff
            if key in (27,ord("q")) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                return
            if key in (13,10) and idx<len(REGIONS):
                if len(active)<3 or abs(cv2.contourArea(np.asarray(active,dtype=np.float32)))<1e-6:
                    print("A region needs at least 3 vertices and a nonzero area")
                    continue
                polygons[REGIONS[idx]]=list(active)
                active.clear()
                idx+=1
            if key==ord("s") and idx==len(REGIONS):
                write_json(output,dict(coordinate_system="normalized",source_video=str(Path(video_path).resolve()),
                                       reference_size=[w,h],polygons=polygons))
                print("Saved",output)
                return
    finally:
        cv2.destroyAllWindows()
