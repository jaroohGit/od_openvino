from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
from openvino import get_version, opset10


def resolve_default_image() -> Path | None:
    script_path = Path(__file__).resolve()
    project_root = script_path.parents[1]
    candidate = project_root.parent / "bus.jpg"
    return candidate if candidate.exists() else None


def build_identity_pipeline(core: ov.Core, width: int, height: int, device: str):
    inp = opset10.parameter([1, 3, height, width], ov.Type.f32, name="input")
    out = opset10.result(inp, name="output")
    model = ov.Model([out], [inp], "identity_model")
    return core.compile_model(model, device)


def to_tensor(image_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    resized = cv2.resize(image_bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    chw = resized.transpose(2, 0, 1)
    return np.expand_dims(chw, axis=0).astype(np.float32) / 255.0


def from_tensor(tensor: np.ndarray) -> np.ndarray:
    chw = tensor[0]
    hww = chw.transpose(1, 2, 0)
    image = np.clip(hww * 255.0, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare baseline imread vs OpenVINO imread with two windows"
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to image file")
    parser.add_argument("--device", type=str, default="CPU", help="OpenVINO device")
    parser.add_argument("--loops", type=int, default=200, help="Benchmark loops")
    args = parser.parse_args()

    image_path = args.image or resolve_default_image()
    if image_path is None:
        raise FileNotFoundError(
            "No default image found. Pass --image path/to/image.jpg"
        )

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    h, w = image.shape[:2]
    core = ov.Core()
    available_devices = core.available_devices
    if args.device not in available_devices:
        raise ValueError(f"Device '{args.device}' is not available. Choose from: {available_devices}")

    compiled_model = build_identity_pipeline(core, w, h, args.device)
    input_port = compiled_model.input(0)
    output_port = compiled_model.output(0)

    tensor = to_tensor(image, w, h)

    start_baseline = time.perf_counter()
    for _ in range(max(1, args.loops)):
        baseline_img = image.copy()
    baseline_ms = (time.perf_counter() - start_baseline) * 1000.0 / max(1, args.loops)

    start_ov = time.perf_counter()
    for _ in range(max(1, args.loops)):
        result = compiled_model({input_port: tensor})
    ov_ms = (time.perf_counter() - start_ov) * 1000.0 / max(1, args.loops)

    openvino_img = from_tensor(result[output_port])

    cv2.putText(
        baseline_img,
        f"Baseline imread | {baseline_ms:.3f} ms",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 200, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        openvino_img,
        f"OpenVINO({args.device}) | {ov_ms:.3f} ms",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    print(f"OpenVINO version: {get_version()}")
    print(f"Available devices: {available_devices}")
    print(f"Image loaded: {image_path}")
    print(f"Image shape: {image.shape}")
    print(f"Baseline avg: {baseline_ms:.3f} ms")
    print(f"OpenVINO avg: {ov_ms:.3f} ms")

    cv2.imshow("imread_baseline", baseline_img)
    cv2.imshow("imread_openvino", openvino_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
