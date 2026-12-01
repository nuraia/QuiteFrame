#!/usr/bin/env python3
"""Capture REPRODUCIBLE paired images for three QuietFrame background scenarios.

Run beside the EXISTING app.py, detector.py, run_temporal_step1.py,
temporal_privacy.py and temporal_privacy_v2.py. This script does NOT edit them.

For each selected source frame it saves:
  before: same segmented speaker + unmasked original background;
  after:  same segmented speaker + YuNet/TemporalGuardV2/opaque-masked background;
  background raw and masked, without the speaker;
  a before/after comparison image.

All detections and tracker updates are made consecutively from frame zero,
even if only selected frames are saved. This ensures hold=3 or 5 is valid.

This is a visual review, NOT a privacy-accuracy or anonymization guarantee.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

from app import PersonSegmenter, resize_cover, enhance_foreground
from detector import YuNetDetector
from temporal_privacy_v2 import TemporalPrivacyGuardV2
from run_temporal_step1 import protect


SCENES = ("ordinary", "reflection", "crowded")


def open_video(path: Path, label: str):
    if not path.is_file():
        raise FileNotFoundError(f"{label} video does not exist: {path}")
    stream = cv2.VideoCapture(str(path))
    if not stream.isOpened():
        raise RuntimeError(f"Could not open {label} video: {path}")
    return stream


def read_frame(cap, label: str, frame_id: int, w: int, h: int):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"{label} ended before source frame {frame_id}. "
                           "Use smaller --frames or check the video.")
    return resize_cover(frame, w, h)


def get_alpha_and_speaker(segmenter, foreground):
    """Exactly the alpha scaling, softening, and foreground enhancement in app.py."""
    rgb = cv2.cvtColor(foreground, cv2.COLOR_BGR2RGB)
    result = segmenter.model.process(rgb)
    if result.segmentation_mask is None:
        return None, None
    alpha = result.segmentation_mask.astype(np.float32)
    alpha = cv2.resize(alpha, (foreground.shape[1], foreground.shape[0]))
    alpha = np.clip((alpha - 0.25) / 0.55, 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha, (7, 7), 0)
    alpha = np.clip(alpha, 0.0, 1.0)
    if float(alpha.max()) < 0.05:
        return None, None
    enhanced = enhance_foreground(foreground).astype(np.float32)
    return alpha[:, :, None], enhanced


def blend(enhanced, alpha, background):
    return np.clip(
        enhanced * alpha + background.astype(np.float32) * (1.0 - alpha),
        0, 255
    ).astype(np.uint8)


def labeled_pair(before, after, scene, frame_id, dets, masks, held):
    h, w = before.shape[:2]
    header = 67
    full = np.full((h + header, 2 * w, 3), 245, dtype=np.uint8)
    full[header:, :w] = before
    full[header:, w:] = after

    cv2.putText(full, f"{scene.upper()} | source frame {frame_id}",
                (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(full, "BEFORE: speaker + original background",
                (12, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(full, f"AFTER: YuNet masks {masks} (held {held}) / detections {dets}",
                (w + 12, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                (40, 40, 40), 1, cv2.LINE_AA)
    return full


def three_scene_sheet(images, frame_id):
    """Only uses the actual images recorded above, never generated backgrounds."""
    scene_order = ("ordinary", "reflection", "crowded")
    row_h, row_w = next(iter(images.values())).shape[:2]
    canvas = np.full((row_h * 3 + 42, row_w, 3), 248, dtype=np.uint8)
    cv2.putText(canvas, f"QuietFrame visual review | SAME speaker/source frame {frame_id}",
                (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2, cv2.LINE_AA)
    for row_idx, name in enumerate(scene_order):
        canvas[42 + row_idx * row_h : 42 + (row_idx + 1) * row_h] = images[name]
    return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--foreground", type=Path, required=True)
    p.add_argument("--ordinary", type=Path, required=True,
                   help="Moderate background with about 2-3 people, e.g. crowd.mp4")
    p.add_argument("--reflection", type=Path, required=True,
                   help="Office glass-reflection background, e.g. office.mp4")
    p.add_argument("--crowded", type=Path, required=True,
                   help="Dense background, e.g. crowd2.mp4")
    p.add_argument("--frames", type=int, nargs="+", default=[10, 20, 40, 60],
                   help="Zero-based source frame indices to save, e.g. 10 20 40 60")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--hold", type=int, default=3)
    p.add_argument("--yunet-threshold", type=float, default=0.65)
    p.add_argument("--padding", type=float, default=0.25)
    p.add_argument("--output", type=Path, default=Path("results/three_case_review"))
    args = p.parse_args()

    if not args.frames or min(args.frames) < 0 or len(set(args.frames)) != len(args.frames):
        p.error("--frames must contain unique nonnegative source frame indices")
    if args.width < 64 or args.height < 64 or args.threads < 1 or args.hold < 0:
        p.error("Invalid width / height / threads / hold")
    if not 0 <= args.yunet_threshold <= 1 or not 0 <= args.padding <= 1:
        p.error("Threshold / padding must be within [0, 1]")
    cv2.setNumThreads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in SCENES:
        (args.output / name).mkdir(exist_ok=True)

    cap_fg = open_video(args.foreground, "foreground")
    bg_paths = {name: getattr(args, name) for name in SCENES}
    caps_bg = {}
    segmenter = None
    rows = []
    capture_pairs = {frame_id: {} for frame_id in args.frames}
    try:
        caps_bg = {name: open_video(bg_paths[name], name) for name in SCENES}
        detector = YuNetDetector(args.width, args.height,
                                 score_threshold=args.yunet_threshold)
        segmenter = PersonSegmenter()
        guards = {name: TemporalPrivacyGuardV2(max_missed=args.hold)
                  for name in SCENES}

        desired = set(args.frames)
        for frame_id in range(max(desired) + 1):
            fg = read_frame(cap_fg, "foreground", frame_id,
                            args.width, args.height)
            bg_frames = {name: read_frame(caps_bg[name], name, frame_id,
                                         args.width, args.height)
                         for name in SCENES}

            # Process EVERY foreground frame in sequence, as the integrated
            # application does. Both before and after use the SAME alpha.
            alpha, enhanced = get_alpha_and_speaker(segmenter, fg)
            if frame_id in desired and alpha is None:
                raise RuntimeError(f"Foreground segmentation failed on selected "
                                   f"frame {frame_id}; no misleading pair was saved.")

            for scene, bg in bg_frames.items():
                detections = detector.detect(bg)
                tracks = guards[scene].update(
                    detections, bg.shape, frame_advance=1
                )

                if frame_id not in desired:
                    continue

                masked_bg, roi_boxes = protect(bg, tracks, padding=args.padding)
                before = blend(enhanced, alpha, bg)
                after = blend(enhanced, alpha, masked_bg)
                folder = args.output / scene
                stem = f"{scene}_f{frame_id:04d}"
                files = {
                    "before": folder / f"{stem}_before.png",
                    "after": folder / f"{stem}_after.png",
                    "side_by_side": folder / f"{stem}_side_by_side.png",
                    "background_original": folder / f"{stem}_background_original.png",
                    "background_masked": folder / f"{stem}_background_masked.png",
                }
                pair = labeled_pair(before, after, scene, frame_id,
                                    len(detections), len(roi_boxes),
                                    sum(t.predicted for t in tracks))
                for key, path in files.items():
                    obj = (
                        before if key == "before" else
                        after if key == "after" else
                        pair if key == "side_by_side" else
                        bg if key == "background_original" else
                        masked_bg
                    )
                    if not cv2.imwrite(str(path), obj):
                        raise RuntimeError(f"Cannot write: {path}")
                capture_pairs[frame_id][scene] = pair
                rows.append({
                    "scene": scene,
                    "foreground_source_frame": frame_id,
                    "background_source_frame": frame_id,
                    "detections": len(detections),
                    "active_masks": len(roi_boxes),
                    "persisted_masks": sum(t.predicted for t in tracks),
                    "hold": args.hold,
                    "before_path": str(files["before"]),
                    "after_path": str(files["after"]),
                    "side_by_side_path": str(files["side_by_side"])
                })
                print(f"{scene:10s} frame {frame_id:3d}: "
                      f"detections={len(detections)} "
                      f"masks={len(roi_boxes)} "
                      f"held={sum(t.predicted for t in tracks)}")
        for frame_id, panels in capture_pairs.items():
            if len(panels) != 3:
                raise RuntimeError(f"Only {len(panels)} scenes captured for frame {frame_id}")
            target = args.output / f"REVIEW_all_three_f{frame_id:04d}.png"
            if not cv2.imwrite(str(target), three_scene_sheet(panels, frame_id)):
                raise RuntimeError(f"Cannot save review sheet: {target}")
            print(f"Saved three-scene review: {target}")
        with (args.output / "capture_manifest.csv").open("w", newline="",
                                                          encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metadata = {
            "created_at": datetime.now().isoformat(),
            "scope": "Paired visual case study, not quantitative privacy evaluation",
            "foreground": str(args.foreground.resolve()),
            "backgrounds": {k: str(v.resolve()) for k, v in bg_paths.items()},
            "frames": args.frames, "resolution": [args.width, args.height],
            "detector": "YuNet", "threshold": args.yunet_threshold,
            "tracker": "TemporalPrivacyGuardV2", "hold": args.hold,
            "padding": args.padding,
            "speaker_segmentation": "MediaPipe Selfie model_selection=0",
            "render": "Same foreground mask for before/after, opaque synthetic cartoon ROI",
            "note": "Masking failures and missed detections remain visible. "
                    "No claims of identity protection should be inferred."
        }
        (args.output / "capture_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"\nDONE. Results: {args.output.resolve()}")
    finally:
        cap_fg.release()
        for cap in caps_bg.values():
            cap.release()
        if segmenter is not None:
            segmenter.close()


if __name__ == "__main__":
    main()
