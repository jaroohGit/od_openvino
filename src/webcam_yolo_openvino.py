from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov


def resolve_default_model() -> Path | None:
    script_path = Path(__file__).resolve()
    project_root = script_path.parents[1]
    candidate = project_root.parent / "yolov8n.pt"
    return candidate if candidate.exists() else None


def export_pt_to_onnx(pt_path: Path, imgsz: int) -> Path:
    """Export .pt model to ONNX format using ultralytics."""
    from ultralytics import YOLO

    onnx_out = pt_path.parent / f"{pt_path.stem}.onnx"
    if onnx_out.exists():
        print(f"ONNX model already exists: {onnx_out}")
        return onnx_out

    print(f"Exporting {pt_path.name} to ONNX...")
    model = YOLO(str(pt_path))
    exported = model.export(format="onnx", imgsz=imgsz, dynamic=False)
    exported_path = Path(exported) if exported is not None else onnx_out
    if not exported_path.exists():
        raise FileNotFoundError(f"ONNX export failed, file not found: {exported_path}")
    print(f"ONNX saved: {exported_path}")
    return exported_path


def export_onnx_to_openvino(onnx_path: Path) -> Path:
    """Convert ONNX model to OpenVINO IR (.xml/.bin) using mo (model optimizer)."""
    import subprocess
    import sys

    out_dir = onnx_path.parent / f"{onnx_path.stem}_openvino_model"
    xml_path = out_dir / f"{onnx_path.stem}.xml"
    if xml_path.exists():
        print(f"OpenVINO IR already exists: {xml_path}")
        return xml_path

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Converting ONNX -> OpenVINO IR: {onnx_path}")

    cmd = [
        sys.executable, "-m", "openvino.tools.mo",
        "--input_model", str(onnx_path),
        "--output_dir", str(out_dir),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # Fallback: try openvino-dev CLI `mo`
        cmd_mo = ["mo", "--input_model", str(onnx_path), "--output_dir", str(out_dir)]
        result = subprocess.run(cmd_mo, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"OpenVINO model conversion failed:\n{result.stderr}\n{result.stdout}"
        )

    if not xml_path.exists():
        xml_candidates = sorted(out_dir.glob("*.xml"))
        if not xml_candidates:
            raise FileNotFoundError(f"No XML model found in: {out_dir}")
        xml_path = xml_candidates[0]

    print(f"OpenVINO IR saved: {xml_path}")
    return xml_path


def resolve_model_path(model_path: Path, imgsz: int) -> Path:
    suffix = model_path.suffix.lower()
    if suffix == ".xml":
        if not model_path.exists():
            raise FileNotFoundError(f"OpenVINO model not found: {model_path}")
        return model_path
    if suffix == ".onnx":
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        print(f"Converting {model_path.name} to OpenVINO IR...")
        return export_onnx_to_openvino(model_path)
    if suffix == ".pt":
        if not model_path.exists():
            raise FileNotFoundError(f"PyTorch model not found: {model_path}")
        onnx_path = export_pt_to_onnx(model_path, imgsz)
        return export_onnx_to_openvino(onnx_path)
    raise ValueError("--model must be .pt, .onnx, or .xml")


def preprocess(frame: np.ndarray, input_w: int, input_h: int) -> np.ndarray:
    resized = cv2.resize(frame, (input_w, input_h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1)
    tensor = np.expand_dims(chw, axis=0).astype(np.float32) / 255.0
    return tensor


def decode_yolov8(
    pred: np.ndarray,
    input_w: int,
    input_h: int,
    orig_w: int,
    orig_h: int,
    conf_thres: float,
    iou_thres: float,
):
    if pred.ndim == 3:
        pred = pred[0]

    if pred.shape[0] < pred.shape[1]:
        pred = pred.transpose(1, 0)

    boxes_xywh = pred[:, :4]
    class_scores = pred[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]

    keep = scores >= conf_thres
    if not np.any(keep):
        return []

    boxes_xywh = boxes_xywh[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]

    cx = boxes_xywh[:, 0]
    cy = boxes_xywh[:, 1]
    w = boxes_xywh[:, 2]
    h = boxes_xywh[:, 3]

    x1 = (cx - w / 2.0) * (orig_w / input_w)
    y1 = (cy - h / 2.0) * (orig_h / input_h)
    bw = w * (orig_w / input_w)
    bh = h * (orig_h / input_h)

    nms_boxes = np.stack([x1, y1, bw, bh], axis=1).tolist()
    indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), conf_thres, iou_thres)

    if indices is None or len(indices) == 0:
        return []

    detections = []
    for idx in np.array(indices).reshape(-1):
        bx, by, bw, bh = nms_boxes[idx]
        left = int(max(0, min(orig_w - 1, bx)))
        top = int(max(0, min(orig_h - 1, by)))
        right = int(max(left + 1, min(orig_w - 1, bx + bw)))
        bottom = int(max(top + 1, min(orig_h - 1, by + bh)))
        detections.append((left, top, right, bottom, int(class_ids[idx]), float(scores[idx])))

    return detections


def load_class_names(model_path: Path) -> list[str] | None:
    """Try to load class names from a YOLO .pt model."""
    if model_path.suffix.lower() != ".pt" or not model_path.exists():
        return None
    try:
        from ultralytics import YOLO
        yolo = YOLO(str(model_path))
        return [yolo.names[i] for i in range(len(yolo.names))]
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO + OpenVINO webcam object detection")
    parser.add_argument("--model", type=Path, default=None, help="Path to .pt or .xml model")
    parser.add_argument("--camera-id", type=int, default=0, help="Camera index")
    parser.add_argument("--size", type=int, default=640, help="Inference input size")
    parser.add_argument("--device", type=str, default="CPU", help="OpenVINO device")
    parser.add_argument("--conf", type=float, default=0.30, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    args = parser.parse_args()

    model_path = args.model or resolve_default_model()
    if model_path is None:
        raise FileNotFoundError("No default yolov8n.pt found. Pass --model path/to/model.pt")

    core = ov.Core()
    available_devices = core.available_devices
    print(f"OpenVINO version: {ov.get_version()}")
    print(f"Available devices: {available_devices}")

    if args.device not in available_devices:
        raise ValueError(f"Device '{args.device}' is not available. Choose from: {available_devices}")

    class_names = load_class_names(model_path)
    ir_model_path = resolve_model_path(model_path, args.size)
    print(f"Using model: {ir_model_path}")

    model = core.read_model(str(ir_model_path))
    compiled_model = core.compile_model(model, args.device)
    input_port = compiled_model.input(0)
    output_port = compiled_model.output(0)

    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam with id={args.camera_id}")

    prev_time = time.time()
    print("Press 'q' to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Cannot read frame from webcam.")
                break

            h, w = frame.shape[:2]
            inp = preprocess(frame, args.size, args.size)
            result = compiled_model({input_port: inp})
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

            for left, top, right, bottom, cls_id, score in detections:
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 180, 255), 2)
                name = class_names[cls_id] if class_names and cls_id < len(class_names) else ""
                label = f"id:{cls_id} {name} {score:.2f}" if name else f"id:{cls_id} {score:.2f}"
                cv2.putText(
                    frame,
                    label,
                    (left, max(0, top - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 180, 255),
                    2,
                    cv2.LINE_AA,
                )

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(
                frame,
                f"YOLO OpenVINO | FPS: {fps:.1f} | Device: {args.device}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("webcam_yolo_openvino", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
