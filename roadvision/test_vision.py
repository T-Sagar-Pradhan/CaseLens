import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from server import app, decode, iou, MODEL
import pytest
client=TestClient(app)
def test_nms():
    x=np.zeros((1,84,3),np.float32)
    x[0,:4,:]=np.array([[320,321,320],[400,400,400],[160,160,160],[160,160,160]])
    x[0,4,0]=.9;x[0,4,1]=.8;x[0,6,2]=.85
    result=decode(x,640,640,1,0,0,.45)
    assert len(result)==2 and {r["label"] for r in result}=={"person","car"}
    assert all(r["review_region"] for r in result)
def test_validation():
    assert client.get("/api/health").status_code==200
    assert client.post("/api/detect/image",files={"file":("bad.jpg",b"bad","image/jpeg")}).status_code==400
    assert client.post("/api/detect/image?confidence=0.99",files={"file":("bad.jpg",b"x","image/jpeg")}).status_code==422
    assert client.post("/api/detect/image",files={"file":("bad.jpg",b"x"*(12*1024*1024+1),"image/jpeg")}).status_code==413
@pytest.mark.skipif(not MODEL.exists(),reason="verified assets not installed")
def test_blank_real_inference():
    image=Image.new("RGB",(320,240),"black");data=io.BytesIO();image.save(data,format="PNG")
    response=client.post("/api/detect/image",files={"file":("blank.png",data.getvalue(),"image/png")})
    assert response.status_code==200 and response.json()["width"]==320 and response.json()["detections"]==[]
@pytest.mark.skipif(not MODEL.exists(),reason="verified assets not installed")
def test_sample_real_inference():
    from pathlib import Path
    p=Path(__file__).parent/"public/sample.jpg"
    if not p.exists():pytest.skip("sample not installed")
    response=client.post("/api/detect/image",files={"file":("sample.jpg",p.read_bytes(),"image/jpeg")})
    assert response.status_code==200
    assert {"person","bus"}<={b["label"] for b in response.json()["detections"]}
