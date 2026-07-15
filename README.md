# od_openvino

Minimal OpenVINO + Python project for image and webcam display tests.

## What this project includes

- `src/test_imread.py`: baseline vs OpenVINO image test using OpenCV `imread` with 2 windows.
- `src/webcam_openvino.py`: webcam capture and live display using an in-memory OpenVINO identity model.
- `src/webcam_yolo_openvino.py`: webcam object detection with YOLO + OpenVINO.

## Setup

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

Image comparison test (2 windows):

```bash
python src/test_imread.py
```

- If `../bus.jpg` exists next to this project folder, it is used automatically.
- Or pass your own image:

```bash
python src/test_imread.py --image path/to/your_image.jpg
```

- Optional benchmark/device args:

```bash
python src/test_imread.py --image path/to/your_image.jpg --device CPU --loops 300
```

Webcam test:

```bash
python src/webcam_openvino.py
```

Optional parameters:

```bash
python src/webcam_openvino.py --camera-id 0 --width 640 --height 640 --device CPU
```

Press `q` to exit webcam mode.

YOLO OpenVINO webcam detection:

```bash
python src/webcam_yolo_openvino.py
```

- Default model is `../yolov8n.pt` (auto-export to OpenVINO IR on first run).
- You can also pass a direct OpenVINO XML model:

```bash
python src/webcam_yolo_openvino.py --model path/to/model.xml --device CPU --size 640
```
