from pathlib import Path
from .common import box_center

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

def fetch_mediapipe(path):
    import urllib.request
    import hashlib
    path = Path(path)
    if path.exists():
        raise ValueError("Model already exists; will not overwrite: " + str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".download")
    try:
        urllib.request.urlretrieve(MODEL_URL,str(tmp))
        if tmp.stat().st_size < 100000:
            raise ValueError("Downloaded file is too small for a hand landmarker model")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    print("Saved",path,"sha256",hashlib.sha256(path.read_bytes()).hexdigest())

class MediaPipeDetector:
    def __init__(self, weights, max_hands=4, conf=0.5, video=False):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        if not Path(weights).exists():
            raise FileNotFoundError("Download hand_landmarker.task with fetch-mediapipe first")
        self.mp = mp
        self.video = video
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_buffer=Path(weights).read_bytes()),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_hands=max_hands,min_hand_detection_confidence=conf,
            min_hand_presence_confidence=conf,min_tracking_confidence=conf)
        self.model = vision.HandLandmarker.create_from_options(options)
        self.last_timestamp = -1

    def predict(self, image, timestamp_ms=0):
        import cv2
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        if self.video:
            timestamp_ms = max(self.last_timestamp+1,int(timestamp_ms))
            result = self.model.detect_for_video(mp_image,timestamp_ms)
            self.last_timestamp = timestamp_ms
        else:
            result = self.model.detect(mp_image)
        h,w = image.shape[:2]
        hands = []
        for i,landmarks in enumerate(result.hand_landmarks):
            points = [[p.x*w,p.y*h] for p in landmarks]
            xs,ys = [p[0] for p in points],[p[1] for p in points]
            # Derived landmark extent with 10% padding, not an independent box detector.
            px,py = max(2,(max(xs)-min(xs))*0.1),max(2,(max(ys)-min(ys))*0.1)
            box = [max(0,min(xs)-px),max(0,min(ys)-py),min(w,max(xs)+px),min(h,max(ys)+py)]
            if box[2]<=box[0] or box[3]<=box[1]:
                continue
            categories = result.handedness[i] if i<len(result.handedness) else []
            palm_ids = [0,5,9,13,17]
            palm = [sum(points[j][k] for j in palm_ids)/len(palm_ids) for k in (0,1)]
            hands.append(dict(bbox=box,score=None,landmarks=points,wrist=points[0],
                              palm=palm,bbox_center=box_center(box),
                              handedness=categories[0].category_name if categories else "unknown",
                              handedness_score=categories[0].score if categories else None,
                              evidence="observed"))
        return hands

    def close(self):
        self.model.close()

class YoloDetector:
    def __init__(self, weights, conf=0.25, device="0", imgsz=640):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        names = list(self.model.names.values())
        if len(names)!=1 or names[0]!="hand":
            raise ValueError("Inference requires a trained single-class hand checkpoint. yolo11n.pt is COCO initialization only.")
        self.conf,self.device,self.imgsz = conf,device,imgsz

    def predict(self,image,timestamp_ms=0):
        result = self.model.predict(image,conf=self.conf,device=self.device,imgsz=self.imgsz,verbose=False)[0]
        hands = []
        for b in result.boxes:
            box = b.xyxy[0].cpu().tolist()
            hands.append(dict(bbox=box,score=float(b.conf[0]),bbox_center=box_center(box),
                              evidence="observed"))
        return hands

    def close(self):
        pass

def make_detector(backend,weights,conf,device,imgsz,max_hands=4,video=False):
    if backend=="mediapipe":
        return MediaPipeDetector(weights,max_hands,conf,video)
    return YoloDetector(weights,conf,device,imgsz)
