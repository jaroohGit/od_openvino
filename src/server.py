from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path
from typing import Generator

import cv2
import numpy as np
import openvino as ov
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from webcam_yolo_openvino import (
    decode_yolov8,
    load_class_names,
    preprocess,
    resolve_default_model,
    resolve_model_path,
)

app = FastAPI(title="YOLO OpenVINO Detection Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Shared state (written by detection thread, read by API handlers)
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_state: dict = {
    "frame": None,
    "detections": [],
    "fps": 0.0,
    "running": False,
    "od_enabled": True,
    "cam_enabled": True,
}


# ---------------------------------------------------------------------------
# MJPEG helpers
# ---------------------------------------------------------------------------

def _jpeg_bytes(frame: np.ndarray) -> bytes:
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


def _mjpeg_generator() -> Generator[bytes, None, None]:
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    while True:
        with _lock:
            frame = _state["frame"]
        if frame is None:
            time.sleep(0.033)
            continue
        yield boundary + _jpeg_bytes(frame) + b"\r\n"
        time.sleep(0.033)


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.get("/video_feed")
def video_feed() -> StreamingResponse:
    """MJPEG stream — use as <img src='http://localhost:8000/video_feed'>."""
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/detections")
def get_detections() -> JSONResponse:
    """Latest detection results and FPS."""
    with _lock:
        return JSONResponse(
            {"detections": _state["detections"], "fps": _state["fps"]}
        )


@app.get("/status")
def get_status() -> JSONResponse:
    with _lock:
        return JSONResponse(
            {
                "running": _state["running"],
                "od_enabled": _state["od_enabled"],
                "cam_enabled": _state["cam_enabled"],
            }
        )


@app.post("/detection/toggle")
def toggle_detection() -> JSONResponse:
    """Toggle object detection on/off."""
    with _lock:
        _state["od_enabled"] = not _state["od_enabled"]
        new_state = _state["od_enabled"]
    print(f"Object detection {'enabled' if new_state else 'disabled'}")
    return JSONResponse({"od_enabled": new_state})


@app.post("/camera/toggle")
def toggle_camera() -> JSONResponse:
    """Toggle camera feed on/off."""
    with _lock:
        _state["cam_enabled"] = not _state["cam_enabled"]
        new_state = _state["cam_enabled"]
    print(f"Camera {'enabled' if new_state else 'disabled'}")
    return JSONResponse({"cam_enabled": new_state})


@app.post("/camera/off")
def camera_off() -> JSONResponse:
    """Turn camera off — called when frontend closes."""
    with _lock:
        _state["cam_enabled"] = False
    print("Camera off (frontend closed)")
    return JSONResponse({"cam_enabled": False})


@app.post("/camera/on")
def camera_on() -> JSONResponse:
    """Turn camera on — called when frontend opens."""
    with _lock:
        _state["cam_enabled"] = True
    print("Camera on (frontend opened)")
    return JSONResponse({"cam_enabled": True})


# ---------------------------------------------------------------------------
# Detection loop (background thread)
# ---------------------------------------------------------------------------

def _run_detection(args: argparse.Namespace) -> None:
    model_path: Path = args.model or resolve_default_model()
    if model_path is None:
        raise FileNotFoundError(
            "No default yolov8n.pt found. Pass --model path/to/model.pt"
        )

    class_names = load_class_names(model_path)
    ir_model_path = resolve_model_path(model_path, args.size)
    print(f"Using model: {ir_model_path}")

    core = ov.Core()
    print(f"OpenVINO version: {ov.get_version()}")
    print(f"Available devices: {core.available_devices}")

    model = core.read_model(str(ir_model_path))
    compiled = core.compile_model(model, args.device)
    input_port = compiled.input(0)
    output_port = compiled.output(0)

    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera id={args.camera_id}")

    with _lock:
        _state["running"] = True

    prev_time = time.time()
    print("Detection loop started.")

    # placeholder frame for when camera is off
    _blank: np.ndarray | None = None

    try:
        while True:
            with _lock:
                cam_enabled = _state["cam_enabled"]
                od_enabled = _state["od_enabled"]

            if not cam_enabled:
                if _blank is None:
                    # build blank frame once we know the camera resolution
                    test_ok, test_frame = cap.read()
                    if test_ok:
                        _blank = np.zeros_like(test_frame)
                    else:
                        _blank = np.zeros((480, 640, 3), dtype=np.uint8)
                frame = _blank.copy()
                cv2.putText(
                    frame, "Camera OFF", (frame.shape[1] // 2 - 120, frame.shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (80, 80, 80), 3, cv2.LINE_AA,
                )
                with _lock:
                    _state["frame"] = frame
                    _state["detections"] = []
                time.sleep(0.1)
                continue

            ok, frame = cap.read()
            if not ok:
                print("Cannot read frame — stopping.")
                break

            h, w = frame.shape[:2]
            _blank = None  # reset blank so size stays correct after re-enable
            inp = preprocess(frame, args.size, args.size)
            result = compiled({input_port: inp})
            pred = result[output_port]

            detections = decode_yolov8(
                pred=pred,
                input_w=args.size,
                input_h=args.size,
                orig_w=w,
                orig_h=h,
                conf_thres=args.conf,
                iou_thres=args.iou,
            )

            det_list = []
            if od_enabled:
                for left, top, right, bottom, cls_id, score in detections:
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 180, 255), 2)
                    name = (
                        class_names[cls_id]
                        if class_names and cls_id < len(class_names)
                        else str(cls_id)
                    )
                    label = f"id:{cls_id} {name} {score:.2f}"
                    cv2.putText(
                        frame, label, (left, max(0, top - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 255), 2, cv2.LINE_AA,
                    )
                    det_list.append(
                        {
                            "id": cls_id,
                            "label": name,
                            "score": round(score, 3),
                            "box": [left, top, right, bottom],
                        }
                    )
            else:
                cv2.putText(
                    frame, "OD: OFF", (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2, cv2.LINE_AA,
                )

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | Device: {args.device}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            with _lock:
                _state["frame"] = frame.copy()
                _state["detections"] = det_list
                _state["fps"] = round(fps, 1)
    finally:
        cap.release()
        with _lock:
            _state["running"] = False
        print("Detection loop stopped.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO OpenVINO detection server")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--device", type=str, default="CPU")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # Start detection in background thread
    t = threading.Thread(target=_run_detection, args=(args,), daemon=True)
    t.start()

    uvicorn.run(app, host=args.host, port=args.port)
