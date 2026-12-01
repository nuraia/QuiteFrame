"""QuietFrame Experiment 1: CPU-only background face anonymization benchmark.

Drop this file next to the EXISTING detector.py and privacy.py. Neither file is edited.

Inputs: independently licensed foreground speaker image/video and crowded background
image/video. One speaker is assumed in the foreground. All YuNet-detected faces in
the background are anonymized before compositing with MediaPipe Selfie Segmentation.

Runs blur, pixelation and synthetic opaque avatars over the SAME frames with the
SAME ROI geometry. Exports MP4s, per-frame CSV, detections CSV, summary CSV,
metadata JSON and PNG sample frames. It does NOT measure actual privacy recall;
that requires manually annotated ground-truth face boxes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil

from detector import MODEL_PATH, YuNetDetector

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
METHODS = ("avatar", "blur", "pixelate")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resize_cover(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Match the cropping approach already used by the user's existing app.py."""
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Empty input frame")
    scale = max(width / w, height / h)
    rw, rh = max(width, round(w * scale)), max(height, round(h * scale))
    frame = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x, y = (rw - width) // 2, (rh - height) // 2
    return frame[y : y + height, x : x + width]


class MediaSource:
    """Read a video sequentially or repeat a still image, without real-time skips."""

    def __init__(self, name: str, path: Path):
        self.name, self.path = name, path
        if not path.is_file():
            raise FileNotFoundError(f"{name} input does not exist: {path}")
        self.is_image = path.suffix.lower() in IMAGE_TYPES
        self.image = None
        self.capture = None
        if self.is_image:
            # imdecode supports non-ASCII Windows paths better than imread.
            data = np.fromfile(str(path), dtype=np.uint8)
            self.image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if self.image is None:
                raise RuntimeError(f"Unable to decode {name} image: {path}")
        else:
            self.capture = cv2.VideoCapture(str(path))
            if not self.capture.isOpened():
                raise RuntimeError(f"Unable to open {name} video: {path}")

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.is_image:
            return True, self.image.copy()
        return self.capture.read()

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()


def padded_roi(face, w: int, h: int, padding: float = 0.25):
    """A single, common padded ROI for all three methods; x2/y2 exclusive."""
    x1, y1, x2, y2 = [int(x) for x in face[:4]]
    fx = max(1, x2 - x1)
    fy = max(1, y2 - y1)
    dx, dy = round(fx * padding), round(fy * padding)
    a, b = max(0, x1 - dx), max(0, y1 - dy)
    c, d = min(w, x2 + dx), min(h, y2 + dy)
    return (a, b, c, d) if c > a and d > b else None


def paint_synthetic_avatar(roi: np.ndarray) -> None:
    """Fully opaque 2D synthetic avatar. No pretrained generative/identity model."""
    rh, rw = roi.shape[:2]
    roi[:] = (177, 184, 189)  # Opaque base: no original face pixels remain.
    cx, cy = rw // 2, rh // 2
    rx, ry = max(2, int(rw * 0.37)), max(2, int(rh * 0.40))
    # Neutral skin/face shape, hair, eyes and a small smile; all muted BGR colors.
    cv2.ellipse(roi, (cx, cy), (rx, ry), 0, 0, 360, (178, 195, 201), -1, cv2.LINE_AA)
    cv2.ellipse(roi, (cx, cy), (rx, ry), 0, 0, 360, (107, 116, 124), 2, cv2.LINE_AA)
    cv2.ellipse(roi, (cx, cy - ry // 2), (rx, max(2, ry // 2)), 0, 180, 360,
                (111, 120, 127), -1, cv2.LINE_AA)
    eye_y = cy - max(1, ry // 9)
    for x in (cx - max(2, rx // 3), cx + max(2, rx // 3)):
        cv2.circle(roi, (x, eye_y), max(1, min(rx, ry) // 13), (77, 88, 96), -1, cv2.LINE_AA)
    cv2.ellipse(roi, (cx, cy + ry // 4),
                (max(2, rx // 3), max(2, ry // 9)), 0, 0, 180,
                (85, 94, 102), max(1, min(rw, rh) // 50), cv2.LINE_AA)


def anonymize_background(frame: np.ndarray, faces: list, method: str, padding: float):
    out = frame.copy()
    h, w = out.shape[:2]
    regions = []
    for face in faces:
        rect = padded_roi(face, w, h, padding)
        if rect is None:
            continue
        x1, y1, x2, y2 = rect
        patch = out[y1:y2, x1:x2]
        ph, pw = patch.shape[:2]
        if method == "avatar":
            paint_synthetic_avatar(patch)
        elif method == "blur":
            kernel = max(3, int(round(min(pw, ph) * 0.85)) | 1)
            blurred = cv2.GaussianBlur(patch, (kernel, kernel), 0)
            patch[:] = blurred
        elif method == "pixelate":
            small_w = max(1, round(pw / 12))
            small_h = max(1, round(ph / 12))
            small = cv2.resize(patch, (small_w, small_h), interpolation=cv2.INTER_AREA)
            patch[:] = cv2.resize(small, (pw, ph), interpolation=cv2.INTER_NEAREST)
        else:
            raise ValueError(f"Unsupported method: {method}")
        regions.append(rect)
    return out, regions


def foreground_alpha(segmenter, foreground: np.ndarray):
    rgb = cv2.cvtColor(foreground, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    result = segmenter.process(rgb)
    if result.segmentation_mask is None:
        return np.zeros(foreground.shape[:2], dtype=np.float32), False
    mask = result.segmentation_mask.astype(np.float32, copy=False)
    if mask.shape != foreground.shape[:2]:
        mask = cv2.resize(mask, (foreground.shape[1], foreground.shape[0]))
    alpha = np.clip((mask - 0.25) / 0.55, 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha, (7, 7), 0)
    if not np.isfinite(alpha).all() or float(alpha.max()) < 0.05:
        return np.zeros(foreground.shape[:2], dtype=np.float32), False
    return alpha, True


def compose(fg: np.ndarray, bg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    alpha3 = alpha[:, :, None]
    return np.clip(fg.astype(np.float32) * alpha3 +
                   bg.astype(np.float32) * (1.0 - alpha3), 0, 255).astype(np.uint8)


def p95(values) -> float:
    return float(np.percentile(values, 95)) if values else 0.0


def mean(values) -> float:
    return float(np.mean(values)) if values else 0.0


def run_method(args, method: str, outdir: Path, mp, process: psutil.Process):
    print(f"\n[{method}] initializing YuNet + MediaPipe (general model) ...", flush=True)
    detector = YuNetDetector(args.width, args.height, score_threshold=args.score_threshold)
    segmenter = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
    # A few passes prepare model kernels; these warm-up frames are not reported.
    warm_fg = warm_bg = None
    try:
        warm_fg = MediaSource("foreground", args.foreground)
        warm_bg = MediaSource("background", args.background)
        for _ in range(args.warmup):
            fg_ok, fg = warm_fg.read()
            bg_ok, bg = warm_bg.read()
            if not fg_ok or not bg_ok:
                break
            fg = resize_cover(fg, args.width, args.height)
            bg = resize_cover(bg, args.width, args.height)
            faces = detector.detect(bg)
            masked, _ = anonymize_background(bg, faces, method, args.padding)
            alpha, _ = foreground_alpha(segmenter, fg)
            compose(fg, masked, alpha)
    finally:
        if warm_fg:
            warm_fg.close()
        if warm_bg:
            warm_bg.close()

    video_path = outdir / f"{method}_protected.mp4"
    frame_path = outdir / f"{method}_per_frame.csv"
    boxes_path = outdir / f"{method}_detections.csv"
    source_fg = source_bg = writer = None
    per_frame = []
    n = 0
    try:
        source_fg = MediaSource("foreground", args.foreground)
        source_bg = MediaSource("background", args.background)
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 args.output_fps, (args.width, args.height))
        if not writer.isOpened():
            raise RuntimeError("MP4 writer unavailable; confirm your OpenCV build supports mp4v")
        process.cpu_percent(None)
        with frame_path.open("w", newline="", encoding="utf-8") as frame_file, \
             boxes_path.open("w", newline="", encoding="utf-8") as box_file:
            fw, bw = csv.DictWriter(frame_file, fieldnames=[
                "frame", "method", "decode_ms", "detect_ms", "anonymization_ms",
                "segmentation_ms", "composite_ms", "encode_ms", "compute_ms",
                "frame_ms", "detected_faces", "masked_regions", "segmentation_ok",
                "foreground_coverage", "process_cpu_percent", "process_ram_mb"
            ]), csv.writer(box_file)
            fw.writeheader()
            bw.writerow(["frame", "detection_id", "x1", "y1", "x2", "y2", "score",
                         "roi_x1", "roi_y1", "roi_x2", "roi_y2"])
            overall_start = time.perf_counter()
            for i in range(args.frames):
                t0 = time.perf_counter()
                fg_ok, fg = source_fg.read()
                bg_ok, bg = source_bg.read()
                if not fg_ok or not bg_ok:
                    print(f"[{method}] source ended after {i} frames", flush=True)
                    break
                fg = resize_cover(fg, args.width, args.height)
                bg = resize_cover(bg, args.width, args.height)
                t_decode = time.perf_counter()
                faces = detector.detect(bg)
                t_detect = time.perf_counter()
                masked, regions = anonymize_background(bg, faces, method, args.padding)
                t_mask = time.perf_counter()
                alpha, seg_ok = foreground_alpha(segmenter, fg)
                t_segment = time.perf_counter()
                composite = compose(fg, masked, alpha)
                t_composite = time.perf_counter()
                writer.write(composite)
                t_encode = time.perf_counter()

                if i % args.sample_every == 0:
                    # Samples may include source faces; honor the source asset licenses.
                    cv2.imwrite(str(outdir / f"{method}_sample_{i:04d}.png"), composite)
                    if method == args.methods[0]:
                        boxes_preview = bg.copy()
                        for face in faces:
                            x1, y1, x2, y2 = map(int, face[:4])
                            cv2.rectangle(boxes_preview, (x1, y1), (x2, y2), (0, 255, 50), 2)
                        cv2.imwrite(str(outdir / f"background_boxes_{i:04d}.png"), boxes_preview)

                for face_id, face in enumerate(faces):
                    roi = padded_roi(face, args.width, args.height, args.padding)
                    if roi is not None:
                        bw.writerow([i, face_id, *map(int, face[:4]), round(float(face[4]), 5), *roi])
                t_end = time.perf_counter()
                row = {
                    "frame": i, "method": method,
                    "decode_ms": round(1000 * (t_decode - t0), 3),
                    "detect_ms": round(1000 * (t_detect - t_decode), 3),
                    "anonymization_ms": round(1000 * (t_mask - t_detect), 3),
                    "segmentation_ms": round(1000 * (t_segment - t_mask), 3),
                    "composite_ms": round(1000 * (t_composite - t_segment), 3),
                    "encode_ms": round(1000 * (t_encode - t_composite), 3),
                    "compute_ms": round(1000 * (t_composite - t_decode), 3),
                    "frame_ms": round(1000 * (t_encode - t0), 3),
                    "detected_faces": len(faces),
                    "masked_regions": len(regions),
                    "segmentation_ok": int(seg_ok),
                    "foreground_coverage": round(float(alpha.mean()), 5),
                    "process_cpu_percent": round(process.cpu_percent(None), 2),
                    "process_ram_mb": round(process.memory_info().rss / 1048576, 2),
                }
                fw.writerow(row)
                per_frame.append(row)
                n += 1
                if (i + 1) % 30 == 0:
                    frame_file.flush()
                    box_file.flush()
                    print(f"[{method}] {i+1}/{args.frames} frames", flush=True)
            wall_s = time.perf_counter() - overall_start
    finally:
        if writer is not None:
            writer.release()
        if source_fg is not None:
            source_fg.close()
        if source_bg is not None:
            source_bg.close()
        segmenter.close()

    if not per_frame:
        raise RuntimeError(f"No frames were produced for method {method}")
    summary = {
        "method": method,
        "frames": n,
        "wall_seconds": round(wall_s, 3),
        "wall_fps_including_artifacts": round(n / max(1e-9, wall_s), 3),
        "measured_pipeline_fps_excluding_artifacts": round(1000 * n / max(1e-9, sum(r["frame_ms"] for r in per_frame)), 3),
        "mean_compute_ms": round(mean([r["compute_ms"] for r in per_frame]), 3),
        "p50_compute_ms": round(float(np.median([r["compute_ms"] for r in per_frame])), 3),
        "p95_compute_ms": round(p95([r["compute_ms"] for r in per_frame]), 3),
        "mean_detect_ms": round(mean([r["detect_ms"] for r in per_frame]), 3),
        "mean_anonymization_ms": round(mean([r["anonymization_ms"] for r in per_frame]), 3),
        "mean_segmentation_ms": round(mean([r["segmentation_ms"] for r in per_frame]), 3),
        "mean_composite_ms": round(mean([r["composite_ms"] for r in per_frame]), 3),
        "mean_encode_ms": round(mean([r["encode_ms"] for r in per_frame]), 3),
        "mean_process_cpu_percent": round(mean([r["process_cpu_percent"] for r in per_frame]), 3),
        "max_process_ram_mb": round(max(r["process_ram_mb"] for r in per_frame), 3),
        "total_detected_faces": sum(r["detected_faces"] for r in per_frame),
        "total_masked_regions": sum(r["masked_regions"] for r in per_frame),
        "segmentation_failures": sum(not r["segmentation_ok"] for r in per_frame),
        "face_recall_measured": False,
    }
    print(f"[{method}] {n} frames | measured pipeline FPS {summary['measured_pipeline_fps_excluding_artifacts']:.2f}"
          f" | mean compute {summary['mean_compute_ms']:.1f} ms", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foreground", required=True, type=Path, help="Open-license main speaker MP4 or image")
    parser.add_argument("--background", required=True, type=Path, help="Open-license crowded MP4 or image")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output-fps", type=float, default=20.0, help="Output file playback FPS, NOT measured processing FPS")
    parser.add_argument("--score-threshold", type=float, default=0.65)
    parser.add_argument("--padding", type=float, default=0.25, help="Bbox expansion, same for all methods")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--sample-every", type=int, default=30)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.width < 64 or args.height < 64 or args.frames < 1 or args.sample_every < 1:
        parser.error("width/height must be >=64, frames >=1, sample-every >=1")
    if args.warmup < 0 or args.threads < 1 or args.output_fps <= 0 or not (0 <= args.padding <= 1):
        parser.error("Invalid warmup/threads/output-fps/padding")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Methods must be unique")
    for label, src in (("foreground", args.foreground), ("background", args.background)):
        if not src.is_file():
            parser.error(f"{label} path does not exist: {src}")
    if not Path(MODEL_PATH).is_file() or Path(MODEL_PATH).stat().st_size < 200_000:
        parser.error(f"YuNet ONNX file missing or too small: {MODEL_PATH}. "
                     "Keep the working file in your existing models/ directory; "
                     "do not use the GitHub raw LFS pointer as the model.")
    try:
        import mediapipe as mp
        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "selfie_segmentation"):
            raise ImportError("MediaPipe 'solutions.selfie_segmentation' is unavailable")
    except ImportError as e:
        parser.error(f"MediaPipe legacy Selfie Segmentation required: {e}; "
                     "run python -m pip install mediapipe==0.10.21")

    cv2.setNumThreads(args.threads)
    outdir = args.output or (Path(__file__).resolve().parent / "results" /
                                f"privacy_exp1_{datetime.now():%Y%m%d_%H%M%S}")
    outdir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "experiment": "QuietFrame Experiment 1: foreground segmentation plus background face anonymization",
        "timestamp": datetime.now().isoformat(),
        "foreground": str(args.foreground.resolve()),
        "background": str(args.background.resolve()),
        "foreground_sha256": file_sha256(args.foreground),
        "background_sha256": file_sha256(args.background),
        "yunet_model_sha256": file_sha256(Path(MODEL_PATH)),
        "python": sys.version,
        "os": platform.platform(),
        "processor": platform.processor(),
        "opencv": cv2.__version__,
        "mediapipe": mp.__version__,
        "numpy": np.__version__,
        "psutil": psutil.__version__,
        "width": args.width, "height": args.height,
        "frames_requested": args.frames, "threads": args.threads,
        "output_video_fps": args.output_fps,
        "model_selection": 0, "score_threshold": args.score_threshold,
        "roi_padding_fraction": args.padding, "warmup_frames": args.warmup,
        "methods": args.methods,
        "experimental_limitations": [
            "No ground-truth face annotations; anonymization recall is NOT measured.",
            "Blur and pixelation do not guarantee irreversible privacy.",
            "Synthetic avatar is a 2D geometric illustration, not a generative face model.",
            "Foreground segmentation preserves any person segmented in the foreground source.",
            "Measured pipeline FPS includes decode, compute and MP4 encoding; excludes sample image and CSV artifact writing.",
            "Full wall FPS includes saved PNGs and other benchmarking artifacts.",
            "Offline throughput does not establish real-time webcam or conferencing performance.",
            "Each method runs sequentially; repeat and rotate order to limit thermal/order bias."
        ]
    }
    (outdir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    process = psutil.Process()
    summary_rows = []
    for method in args.methods:
        summary_rows.append(run_method(args, method, outdir, mp, process))
    keys = list(summary_rows[0].keys())
    with (outdir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary_rows)
    print("\nSaved experiment:", outdir)
    print("Results:", outdir / "summary.csv")
    print("Privacy recall NOT measured: annotate independent ground-truth faces first.")


if __name__ == "__main__":
    main()
