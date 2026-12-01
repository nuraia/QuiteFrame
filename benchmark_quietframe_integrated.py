"""QuietFrame controlled, source-frame-by-source-frame end-to-end benchmark.

Run beside the ORIGINAL app.py, detector.py, run_temporal_step1.py,
temporal_privacy.py and temporal_privacy_v2.py. Does not modify them.

Each hold configuration processes the same first N foreground/background
source frames, in order, without webcam timing, frame skipping, or GUI.
Uses existing YuNet + MediaPipe Selfie Segmentation + opaque cartoon renderer.

Measured pipeline includes video decoding, cover-resizing, YuNet inference,
V2 temporal tracking, opaque cartoon rendering, speaker segmentation/compositing,
and optional MP4 encoding. Timing excludes initialization and warmup.

Caveats: prerecorded source frames are not real-time webcam acquisition;
GT face-box coverage is geometric, not demonstrated identity protection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil

from temporal_privacy_v2 import TemporalPrivacyGuardV2
from run_temporal_step1 import protect, padded_roi


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_gt(path: Path | None, background: Path, w: int, h: int) -> dict[int, list[list[int]]]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('format') != 'quietframe_background_face_gt_v1':
        raise ValueError('Unexpected annotation format')
    if (data.get('width'), data.get('height')) != (w, h):
        raise ValueError('Annotations were made at a different width/height')
    if data.get('source_sha256') != file_sha256(background):
        raise ValueError('Annotations do not match this exact background video (SHA-256 mismatch)')
    return {int(k): v for k, v in data['annotated_frames'].items()}


def mask_for_tracks(tracks, w: int, h: int, pad: float) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.bool_)
    for track in tracks:
        rect = padded_roi(track.box, w, h, pad)
        if rect is None:
            continue
        x1, y1, x2, y2 = rect
        mask[y1:y2, x1:x2] = True
    return mask


def coverage_rows(mask: np.ndarray, gt_boxes: list[list[int]], hold: int, repeat: int,
                  frame_no: int, threshold: float):
    results = []
    for index, box in enumerate(gt_boxes):
        x1, y1, x2, y2 = (int(v) for v in box[:4])
        coverage = float(mask[y1:y2, x1:x2].mean())
        results.append({
            'hold': hold, 'repeat': repeat, 'source_frame': frame_no,
            'face_index': index,
            'face_type': 'actual' if index < 2 else 'reflection',
            'coverage_fraction': round(coverage, 6),
            'exposed_at_95': int(coverage < threshold),
        })
    return results


def new_video_reader(path: Path, name: str):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'Could not open {name}: {path}')
    return cap


def read_required(cap, name: str, i: int):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f'{name} ended before requested source frame {i}. Choose a shorter --frames.')
    return frame


def trial(args, hold: int, repeat: int, ground: dict[int, list[list[int]]], output: Path):
    # Lazy imports allow importing and unit-checking helper functions without MediaPipe.
    from app import PersonSegmenter, resize_cover
    from detector import YuNetDetector

    fg_cap = new_video_reader(args.foreground, 'foreground')
    bg_cap = new_video_reader(args.background, 'background')
    segmenter = None
    writer = None
    detector = None
    rows = []
    face_rows = []
    process = psutil.Process()
    process.cpu_percent(None)
    try:
        detector = YuNetDetector(args.width, args.height, score_threshold=args.yunet_threshold)
        segmenter = PersonSegmenter()
        tracker = TemporalPrivacyGuardV2(max_missed=hold,
                                          min_iou=args.min_iou,
                                          max_center_distance=args.max_center_distance)
        # Warm up with the first source frame; then restore both streams to frame zero.
        first_fg = read_required(fg_cap, 'foreground', 0)
        first_bg = read_required(bg_cap, 'background', 0)
        fg_warm = resize_cover(first_fg, args.width, args.height)
        bg_warm = resize_cover(first_bg, args.width, args.height)
        for _ in range(args.warmup):
            detector.detect(bg_warm)
            segmenter.composite(fg_warm, bg_warm)
        fg_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        bg_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        if args.save_videos and repeat == 1:
            target = output / f'quietframe_hold{hold}_protected.mp4'
            writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'mp4v'),
                                     args.output_fps, (args.width, args.height))
            if not writer.isOpened():
                raise RuntimeError(f'Unable to create video {target}')

        for source_frame in range(args.frames):
            start = time.perf_counter()
            raw_fg = read_required(fg_cap, 'foreground', source_frame)
            raw_bg = read_required(bg_cap, 'background', source_frame)
            foreground = resize_cover(raw_fg, args.width, args.height)
            background = resize_cover(raw_bg, args.width, args.height)
            after_decode = time.perf_counter()

            detections = detector.detect(background)
            after_detect = time.perf_counter()

            tracks = tracker.update(detections, background.shape, frame_advance=1)
            after_track = time.perf_counter()

            safe_bg, regions = protect(background, tracks, padding=args.padding)
            after_mask = time.perf_counter()

            composite, seg_ok, foreground_coverage = segmenter.composite(foreground, safe_bg)
            after_segment = time.perf_counter()

            if writer is not None:
                writer.write(composite)
            end = time.perf_counter()
            total_ms = (end-start) * 1000
            rows.append({
                'hold': hold, 'repeat': repeat, 'source_frame': source_frame,
                'processing_ms': round(total_ms, 4),
                'decode_resize_ms': round((after_decode-start)*1000, 4),
                'detect_ms': round((after_detect-after_decode)*1000, 4),
                'track_ms': round((after_track-after_detect)*1000, 4),
                'mask_render_ms': round((after_mask-after_track)*1000, 4),
                'segmentation_composite_ms': round((after_segment-after_mask)*1000, 4),
                'encode_ms': round((end-after_segment)*1000, 4),
                'detected_faces': len(detections),
                'active_masks': len(tracks),
                'persisted_masks': sum(t.predicted for t in tracks),
                'suppressed_ghost_masks': len(tracker.last_suppressed_track_ids),
                'segmentation_ok': int(seg_ok),
                'foreground_coverage': round(foreground_coverage, 6),
                'cpu_percent_process': round(process.cpu_percent(None), 4),
                'ram_mb_process': round(process.memory_info().rss / 1048576, 4),
                'background_frame_index': source_frame,
                'background_frame_advance': 1,
            })
            if source_frame in ground:
                frame_mask = mask_for_tracks(tracks, args.width, args.height, args.padding)
                face_rows.extend(coverage_rows(frame_mask, ground[source_frame],
                                               hold, repeat, source_frame,
                                               args.coverage_threshold))
        return rows, face_rows
    finally:
        fg_cap.release()
        bg_cap.release()
        if writer is not None:
            writer.release()
        if segmenter is not None:
            segmenter.close()


def mean(data, column):
    return float(statistics.mean(row[column] for row in data)) if data else float('nan')


def make_summary(rows, faces, warmup=0):
    keys = sorted(set((r['hold'], r['repeat']) for r in rows))
    summaries = []
    for hold, repeat in keys:
        sub = [r for r in rows if (r['hold'], r['repeat']) == (hold, repeat)]
        durations = np.asarray([r['processing_ms'] for r in sub], dtype=float)
        subset_faces = [r for r in faces if (r['hold'], r['repeat']) == (hold, repeat)]
        mean_ms = float(durations.mean())
        total_ms = float(durations.sum())
        exposed = sum(r['exposed_at_95'] for r in subset_faces)
        summaries.append({
            'hold': hold, 'repeat': repeat,
            'frames': len(sub),
            'throughput_fps_measured': round(1000.0*len(sub)/total_ms, 3),
            'mean_processing_ms': round(mean_ms, 3),
            'p95_processing_ms': round(float(np.percentile(durations, 95)), 3),
            'mean_decode_resize_ms': round(mean(sub, 'decode_resize_ms'), 3),
            'mean_detect_ms': round(mean(sub, 'detect_ms'), 3),
            'mean_track_ms': round(mean(sub, 'track_ms'), 3),
            'mean_mask_render_ms': round(mean(sub, 'mask_render_ms'), 3),
            'mean_segmentation_composite_ms': round(mean(sub, 'segmentation_composite_ms'), 3),
            'mean_encode_ms': round(mean(sub, 'encode_ms'), 3),
            'mean_cpu_percent_process': round(mean(sub, 'cpu_percent_process'), 3),
            'mean_ram_mb_process': round(mean(sub, 'ram_mb_process'), 3),
            'segmentation_ok_frames': sum(r['segmentation_ok'] for r in sub),
            'total_detected_boxes': sum(r['detected_faces'] for r in sub),
            'persisted_mask_instances': sum(r['persisted_masks'] for r in sub),
            'gt_face_instances': len(subset_faces),
            'gt_exposed_at_95': exposed,
            'gt_exposure_percent': round(100*exposed/len(subset_faces), 2) if subset_faces else '',
            'gt_mean_coverage_percent': round(100*mean(subset_faces, 'coverage_fraction'), 2) if subset_faces else '',
        })
    return summaries


def csv_out(path, rows):
    if not rows:
        raise ValueError('Cannot write an empty table')
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--foreground', type=Path, required=True)
    p.add_argument('--background', type=Path, required=True)
    p.add_argument('--annotations', type=Path)
    p.add_argument('--output', type=Path, default=Path('results/final_integrated_80'))
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=360)
    p.add_argument('--frames', type=int, default=80)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--holds', type=int, nargs='+', default=[0,3,5])
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--yunet-threshold', type=float, default=.65)
    p.add_argument('--padding', type=float, default=.25)
    p.add_argument('--coverage-threshold', type=float, default=.95)
    p.add_argument('--min-iou', type=float, default=.10)
    p.add_argument('--max-center-distance', type=float, default=.85)
    p.add_argument('--save-videos', action='store_true',
                   help='Write first repetition of each hold to MP4; encoding time then INCLUDED for repetition 1')
    p.add_argument('--output-fps', type=float, default=15.0,
                   help='Container playback FPS only, not measured processing throughput')
    args = p.parse_args()
    if any(not x.is_file() for x in (args.foreground, args.background)):
        p.error('Foreground and background must be existing local MP4 files')
    if args.annotations is not None and not args.annotations.is_file():
        p.error('Annotation file does not exist')
    if (args.width < 64 or args.height < 64 or args.frames < 1 or args.threads < 1 or
        args.repeats < 1 or args.warmup < 0 or args.output_fps <= 0 or any(h < 0 for h in args.holds)):
        p.error('Invalid parameter')
    if not (0 <= args.yunet_threshold <= 1 and 0 <= args.padding <= 1 and
            0 < args.coverage_threshold <= 1):
        p.error('Invalid threshold/padding')
    cv2.setNumThreads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    gt = load_gt(args.annotations, args.background, args.width, args.height)
    all_rows = []
    all_faces = []
    # Rotate execution order on repeated runs, reducing fixed ordering bias.
    holds = list(dict.fromkeys(args.holds))
    for repeat in range(1, args.repeats+1):
        rotated = holds[(repeat-1) % len(holds):] + holds[:(repeat-1) % len(holds)]
        for hold in rotated:
            print(f'Running repeat {repeat}/{args.repeats}, Hold-{hold}: '
                  f'{args.frames} identical prerecorded frame pairs...', flush=True)
            rows, faces = trial(args, hold, repeat, gt, args.output)
            all_rows.extend(rows)
            all_faces.extend(faces)
            print(f'  completed {len(rows)} frames; '
                  f'FPS={1000*len(rows)/sum(r["processing_ms"] for r in rows):.2f}', flush=True)
            csv_out(args.output/'integrated_per_frame.csv', all_rows)
            if all_faces:
                csv_out(args.output/'integrated_per_face.csv', all_faces)

    summaries = make_summary(all_rows, all_faces)
    csv_out(args.output/'integrated_summary.csv', summaries)
    meta = {
        'experiment': 'QuietFrame full integrated benchmark, fixed sequential source frames',
        'timestamp': datetime.now().isoformat(),
        'foreground': str(args.foreground.resolve()), 'background': str(args.background.resolve()),
        'foreground_sha256': file_sha256(args.foreground),
        'background_sha256': file_sha256(args.background),
        'annotation_file': str(args.annotations.resolve()) if args.annotations else None,
        'width': args.width, 'height': args.height, 'frames': args.frames,
        'threads': args.threads, 'repeats': args.repeats,
        'warmup_per_trial': args.warmup, 'holds': holds,
        'yunet_threshold': args.yunet_threshold, 'padding': args.padding,
        'coverage_threshold': args.coverage_threshold,
        'opencv_version': cv2.__version__, 'platform': platform.platform(),
        'save_videos': args.save_videos, 'output_fps_container_only': args.output_fps,
        'scope': 'Two prerecorded MP4 streams. Sequential source-frame processing, no webcam capture, GUI, source skipping, or live media synchronization. Video decoding is included. Encoding included only when --save-videos, and only in repeat 1. Compare timing without --save-videos.',
        'privacy_warning': 'Geometric face-box coverage does not establish irreversible anonymization, non-identifiability, or legal privacy compliance.',
        'foreground_warning': 'segmentation_ok checks the existence/size of the segmentation mask, not correct preservation of the speaker.',
        'detector': 'YuNet', 'segmenter': 'MediaPipe selfie segmentation model_selection=0',
        'mask': 'opaque padded rectangles with synthetic cartoon',
        'tracking': 'TemporalPrivacyGuardV2, frame_advance=1 for all consecutive source frames',
    }
    (args.output/'integrated_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('\nFINAL SUMMARY (each repeat):')
    for row in summaries:
        print(f'Hold-{row["hold"]} repeat {row["repeat"]}: '
              f'{row["throughput_fps_measured"]} FPS, '
              f'{row["p95_processing_ms"]} ms p95, '
              f'{row["gt_exposure_percent"]}% geometric exposure')
    print(f'Saved: {args.output.resolve()}')


if __name__ == '__main__':
    main()
