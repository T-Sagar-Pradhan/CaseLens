"""Fetch the pinned model, checking the SHA-256 before installation."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj
import subprocess

ROOT = Path(__file__).parent
MODEL = ROOT / "public" / "yolov8n.onnx"
URL = "https://huggingface.co/unileon-robotics/YOLO8-ONNX/resolve/66e5888954d3454da709847e77b36df31f756aa9/dynamic/yolov8n.onnx"
HASH = "01d7aa04e4f6a21784ec5dee4b8377d4bd83bec2b85078c99815ec3d3093d49e"
def install():
    if MODEL.exists() and sha256(MODEL.read_bytes()).hexdigest() == HASH:
        return MODEL
    partial = MODEL.with_suffix(".download")
    try:
        with urlopen(URL, timeout=120) as response, partial.open("wb") as output:
            copyfileobj(response, output)
        if sha256(partial.read_bytes()).hexdigest() != HASH:
            raise ValueError("Incorrect model checksum")
        partial.replace(MODEL)
    finally:
        partial.unlink(missing_ok=True)
    return MODEL
if __name__ == "__main__":
    print(install())
