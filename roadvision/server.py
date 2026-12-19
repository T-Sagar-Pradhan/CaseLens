"""Bounded YOLOv8n image and sampled-video demonstration API."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
import time
import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from setup_assets import MODEL, HASH

ROOT = Path(__file__).parent
SIZE = 640
LABELS = "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush".split(",")
Image.MAX_IMAGE_PIXELS = 20_000_000
app = FastAPI(title="RoadVision Detection API", version="2.0.0")
lock = Lock()

@lru_cache(maxsize=1)
def model():
    if not MODEL.exists() or sha256(MODEL.read_bytes()).hexdigest() != HASH:
        raise HTTPException(503, "Verified model unavailable. Run python setup_assets.py.")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(str(MODEL), sess_options=opts, providers=["CPUExecutionProvider"])

def iou(a,b):
    inter = max(0,min(a["x2"],b["x2"])-max(a["x1"],b["x1"]))*max(0,min(a["y2"],b["y2"])-max(a["y1"],b["y1"]))
    aa=(a["x2"]-a["x1"])*(a["y2"]-a["y1"])
    bb=(b["x2"]-b["x1"])*(b["y2"]-b["y1"])
    return inter/max(aa+bb-inter,1e-9)

def decode(output,width,height,scale,px,py,confidence):
    if output.ndim != 3 or output.shape[0] != 1:
        raise ValueError("Unexpected output shape")
    rows = output[0].T if output.shape[1] == 84 else output[0]
    if rows.shape[1] != 84:
        raise ValueError("Unexpected class count")
    scores = rows[:,4:].max(axis=1)
    order = np.argsort(scores)[::-1][:2000]
    result = []
    for index in order:
        score = float(scores[index])
        if not np.isfinite(score) or score < confidence:
            continue
        x,y,w,h = map(float,rows[index,:4])
        if not np.isfinite([x,y,w,h]).all():
            continue
        cls = int(rows[index,4:].argmax())
        box = dict(x1=float(np.clip((x-w/2-px)/scale,0,width)),y1=float(np.clip((y-h/2-py)/scale,0,height)),x2=float(np.clip((x+w/2-px)/scale,0,width)),y2=float(np.clip((y+h/2-py)/scale,0,height)),class_id=cls,label=LABELS[cls],confidence=round(score,5))
        if box["x1"]>=box["x2"] or box["y1"]>=box["y2"]:
            continue
        if any(b["class_id"]==cls and iou(b,box)>.45 for b in result):
            continue
        box["review_region"] = width*.25<(box["x1"]+box["x2"])/2<width*.75 and box["y2"]>height*.65
        result.append(box)
        if len(result)>=100:
            break
    return result

def infer(image,confidence):
    image=ImageOps.exif_transpose(image).convert("RGB")
    width,height=image.size
    scale=min(SIZE/width,SIZE/height)
    rw,rh=max(1,round(width*scale)),max(1,round(height*scale))
    px,py=(SIZE-rw)//2,(SIZE-rh)//2
    frame=Image.new("RGB",(SIZE,SIZE),(114,114,114))
    frame.paste(image.resize((rw,rh),Image.Resampling.BILINEAR),(px,py))
    tensor=np.ascontiguousarray(np.array(frame,dtype=np.float32).transpose(2,0,1)[None]/255)
    with lock:
        session=model()
        t=time.perf_counter()
        output=session.run(None,{session.get_inputs()[0].name:tensor})[0]
        ms=round((time.perf_counter()-t)*1000,2)
    boxes=decode(output,width,height,scale,px,py,confidence)
    return {"width":width,"height":height,"inference_ms":ms,"detections":boxes,"review_count":sum(b["review_region"] for b in boxes)}

def read_bounded(file,limit):
    try:
        data=file.file.read(limit+1)
        if len(data)>limit: raise HTTPException(413,"Upload exceeds size limit")
        if not data: raise HTTPException(400,"Empty upload")
        return data
    finally:
        file.file.close()

@app.get("/api/health")
def health():
    return {"status":"ok","model_present":MODEL.exists(),"model":"YOLOv8n COCO","mode":"research demonstration"}

@app.post("/api/detect/image")
def detect_image(file:UploadFile=File(...),confidence:float=Query(.45,ge=.2,le=.85)):
    data=read_bounded(file,12*1024*1024)
    try:
        with Image.open(BytesIO(data)) as image:
            if image.width*image.height>20_000_000:
                raise HTTPException(413,"Image exceeds pixel limit")
            return infer(image,confidence)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400,"Invalid or oversized image")

@app.post("/api/detect/video")
def detect_video(file:UploadFile=File(...),confidence:float=Query(.45,ge=.2,le=.85)):
    data=read_bounded(file,50*1024*1024)
    with NamedTemporaryFile(suffix=".mp4") as temp:
        temp.write(data);temp.flush()
        capture=cv2.VideoCapture(temp.name)
        try:
            if not capture.isOpened():raise HTTPException(400,"Unable to open video")
            fps=capture.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps<1 or fps>240:raise HTTPException(400,"Unsupported frame rate")
            frames=[]
            for second in range(30):
                capture.set(cv2.CAP_PROP_POS_MSEC,second*1000)
                ok,frame=capture.read()
                if not ok:break
                if frame.shape[0]*frame.shape[1]>20_000_000:raise HTTPException(413,"Frame exceeds pixel limit")
                result=infer(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),confidence)
                result["second"]=second;frames.append(result)
            if not frames:raise HTTPException(400,"No decodable frames")
            return {"sample_interval_seconds":1,"max_seconds":30,"frames":frames}
        finally:
            capture.release()

app.mount("/",StaticFiles(directory=ROOT/"public",html=True),name="studio")
