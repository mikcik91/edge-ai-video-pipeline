#!/usr/bin/env python3
"""Downloads the YOLOv8n ONNX model and the bus.jpg test image into models/."""

import pathlib
import urllib.error
import urllib.parse
import urllib.request

ASSETS = {
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.onnx":
        "yolov8n.onnx",
    # ultralytics.com/images/bus.jpg may serve a Cloudflare challenge page
    # to datacenter IPs (e.g. CI runners); the GitHub raw copy is the same
    # image and is reliably reachable from CI.
    "https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.0/ultralytics/assets/bus.jpg":
        "bus.jpg",
}

# Expected first bytes per file extension, to catch error pages saved
# as if they were assets.
MAGIC = {
    ".onnx": b"\x08",  # protobuf ModelProto: field 1 (ir_version) varint
    ".jpg": b"\xff\xd8",  # JPEG SOI marker
}


def download(url: str, dest: pathlib.Path) -> None:
    # urllib follows 301/302/303/307 itself but rejects 308; retry manually.
    for _ in range(5):
        try:
            urllib.request.urlretrieve(url, dest)
            return
        except urllib.error.HTTPError as exc:
            if exc.code != 308:
                raise
            url = urllib.parse.urljoin(url, exc.headers["Location"])
    raise RuntimeError(f"too many redirects downloading {url}")


def main() -> None:
    out_dir = pathlib.Path(__file__).resolve().parent.parent / "models"
    out_dir.mkdir(exist_ok=True)
    for url, name in ASSETS.items():
        dest = out_dir / name
        if dest.exists():
            print(f"skip {name} (already present)")
            continue
        print(f"downloading {url}")
        download(url, dest)
        magic = MAGIC.get(dest.suffix)
        if magic is not None:
            head = dest.read_bytes()[:4]
            if not head.startswith(magic):
                raise RuntimeError(
                    f"{name}: downloaded content is not a valid {dest.suffix} file")
        print(f"  -> {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
