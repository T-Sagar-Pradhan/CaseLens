# RoadVision — interactive computer vision lab

RoadVision is an AI-assisted portfolio redevelopment of T. Sagar Pradhan's YOLOv8 traffic-obstacle internship concept. It is a computer-vision **research demonstration**, not a collision-avoidance, autonomous-driving or accessibility safety system. The pretrained model detects COCO object categories; no custom training or validated real-world hazard accuracy is claimed.

## Demo

- [Web workspace](https://t-sagar-pradhan.github.io/CaseLens/roadvision/public/)
- Load the attributed sample, upload an image or video, or opt in to the camera. Select **Analyze scene**. The model runs in the browser using ONNX Runtime Web and does not upload media.
- Adjust confidence, review-region overlay and optional spoken review alerts. Inspect detections, heuristic IoU tracking IDs, illustrative perspective projection, and CSV session journal.
- The projection maps 2D bounding-box positions; it does not estimate distance. A lower-center region is an illustrative review heuristic, not danger assessment. Tracking is short-term and can lose IDs across occlusion or frame skips.

## Backend / reproducibility

Use Python 3.12 and Node.js 22. From this folder:

```sh
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python setup_assets.py
python -m pytest -q
node public/test-vision.mjs
uvicorn server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ for the studio and /docs for FastAPI OpenAPI. The backend performs real CPU inference on bounded image uploads and a sampled video prefix (first 30 seconds, one frame/second), with temporary video cleanup. Hosted GitHub Pages is static and runs real inference in-browser; it does not host the Python backend. Do not expose the demonstration API to untrusted traffic without authentication, rate limiting and ingress limits.

```sh
curl -F file=@public/sample.jpg 'http://127.0.0.1:8000/api/detect/image?confidence=0.45'
```

### Browser smoke

```sh
npm install
npx playwright install chromium
npm run assets
npm run test:browser
```

This starts an isolated localhost static web server, tests the real model with the included sample, checks CSV and mobile overflow, and closes it. Use `npm run assets` for an offline-local browser runtime; otherwise the hosted workspace downloads the pinned ONNX Runtime Web version and model.

## Provenance

- Model: pretrained Ultralytics YOLOv8n, exported to ONNX by [unileon-robotics/YOLO8-ONNX](https://huggingface.co/unileon-robotics/YOLO8-ONNX/tree/66e5888954d3454da709847e77b36df31f756aa9/dynamic). Exact model revision and SHA-256 are embedded in both setup and browser loader.
- Model checksum: `01d7aa04e4f6a21784ec5dee4b8377d4bd83bec2b85078c99815ec3d3093d49e`.
- Demo photo: [Ultralytics bus.jpg](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg), resized for this demo. Ultralytics source/model licensing: [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). This student demonstration is distributed under AGPL-3.0; no enterprise license or commercial deployment is claimed.
- Original source and visual design here are supplied for examination and reproducibility. The reconstruction is AI-assisted. No fake accuracy, custom-trained model or real driving outcomes are reported.
