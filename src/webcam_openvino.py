from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import openvino as ov
from openvino import opset10 as opset


def build_identity_pipeline(core: ov.Core, width: int, height: int, device: str):
    # A tiny in-memory OpenVINO graph so webcam frames flow through OV inference.
    inp = opset.parameter([1, 3, height, width], ov.Type.f32, name="input")
    out = opset.result(inp, name="output")
    model = ov.Model([out], [inp], "identity_model")
    compiled_model = core.compile_model(model, device)
    return compiled_model


def frame_to_tensor(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
    chw = resized.transpose(2, 0, 1)
    tensor = np.expand_dims(chw, axis=0).astype(np.float32) / 255.0
    return tensor


def tensor_to_frame(tensor: np.ndarray) -> np.ndarray:
    chw = tensor[0]
    hww = chw.transpose(1, 2, 0)
    frame = np.clip(hww * 255.0, 0, 255).astype(np.uint8)
    frame = np.ascontiguousarray(frame)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Webcam display through OpenVINO")
    parser.add_argument("--camera-id", type=int, default=0, help="Camera index")
    parser.add_argument("--width", type=int, default=640, help="Inference width")
    parser.add_argument("--height", type=int, default=640, help="Inference height")
    parser.add_argument("--device", type=str, default="CPU", help="OpenVINO device")
    args = parser.parse_args()

    core = ov.Core()
    available_devices = core.available_devices
    print(f"OpenVINO version: {ov.get_version()}")
    print(f"Available devices: {available_devices}")

    if args.device not in available_devices:
        raise ValueError(
            f"Device '{args.device}' is not available. Choose from: {available_devices}"
        )

    compiled_model = build_identity_pipeline(core, args.width, args.height, args.device)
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

            input_tensor = frame_to_tensor(frame, args.width, args.height)
            result = compiled_model({input_port: input_tensor})
            ov_frame = tensor_to_frame(result[output_port])

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            text = f"OpenVINO webcam | FPS: {fps:.1f} | Device: {args.device}"
            cv2.putText(
                ov_frame,
                text,
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("webcam_openvino", ov_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
