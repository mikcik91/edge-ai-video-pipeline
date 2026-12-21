#!/usr/bin/env python3
"""Downloads the YOLOv8n ONNX model and the bus.jpg test image into models/."""

import pathlib
import urllib.request

ASSETS = {
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.onnx":
        "yolov8n.onnx",
    "https://ultralytics.com/images/bus.jpg": "bus.jpg",
}


def main() -> None:
    out_dir = pathlib.Path(__file__).resolve().parent.parent / "models"
    out_dir.mkdir(exist_ok=True)
    for url, name in ASSETS.items():
        dest = out_dir / name
        if dest.exists():
            print(f"skip {name} (already present)")
            continue
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dest)
        print(f"  -> {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
