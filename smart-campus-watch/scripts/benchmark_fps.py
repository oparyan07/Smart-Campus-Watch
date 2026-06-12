"""
benchmark_fps.py
Benchmark CPU inference speed (FPS) for a given model/format —
useful for proving "CPU-only inference optimization" claims.

Usage:
    python scripts/benchmark_fps.py --weights models/best.pt --frames 100
    python scripts/benchmark_fps.py --weights models/best.onnx --frames 100
"""

import argparse
import time
import numpy as np
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Benchmark inference FPS")
    parser.add_argument("--weights", type=str, default="models/best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    model = YOLO(args.weights)

    # Dummy frame for benchmarking
    dummy = np.random.randint(0, 255, (args.imgsz, args.imgsz, 3), dtype=np.uint8)

    # Warm-up
    for _ in range(5):
        model.predict(dummy, device=args.device, verbose=False)

    start = time.time()
    for _ in range(args.frames):
        model.predict(dummy, device=args.device, verbose=False)
    elapsed = time.time() - start

    fps = args.frames / elapsed
    print(f"\n===== FPS Benchmark =====")
    print(f"Model       : {args.weights}")
    print(f"Device      : {args.device}")
    print(f"Image size  : {args.imgsz}")
    print(f"Frames      : {args.frames}")
    print(f"Total time  : {elapsed:.2f}s")
    print(f"Avg FPS     : {fps:.2f}")
    print(f"Avg latency : {(elapsed / args.frames) * 1000:.1f} ms/frame")
    print("==========================\n")


if __name__ == "__main__":
    main()
