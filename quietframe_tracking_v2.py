"""QuietFrame full pipeline with source-timeline-aware privacy tracking.

Run beside your current app.py, detector.py, temporal_privacy.py, and
run_temporal_step1.py. Your original files are NOT modified.

The app processes a live webcam foreground over a pre-recorded moving
background, using YuNet and MediaPipe Selfie Segmentation as in app.py.
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil

from temporal_privacy_v2 import TemporalPrivacyGuardV2
from run_temporal_step1 import protect   # fully opaque rectangular avatar ROI


EXTRA_COLUMNS = [
    'privacy_track_ms', 'mask_render_ms', 'observed_background_faces',
    'active_privacy_masks', 'persisted_privacy_masks', 'active_track_ids',
    'persisted_track_ids', 'privacy_fallback', 'background_frame_advance',
    'background_looped', 'background_reused', 'tracker_reset_reason',
    'skipped_source_frames', 'suppressed_ghost_tracks'
]

OLD_COLUMNS = [
    'frame', 'timestamp', 'fps_smoothed', 'processing_ms', 'detect_ms',
    'render_ms', 'faces', 'speaker_matched', 'process_cpu_percent',
    'process_ram_mb', 'segmentation_ms', 'background_faces',
    'foreground_coverage', 'segmentation_ok', 'background_frame_index'
]


def video_epoch(bg, read_started_at: float) -> int:
    """Count complete background MP4 loops, even if an entire loop is skipped."""
    if not bg.loop or bg.total_frames <= 0:
        return 0
    elapsed = max(0, read_started_at - bg.start_time)
    source_position = int(elapsed * bg.fps)
    return source_position // bg.total_frames


def main():
    # Imports here make unit tests of the tracker possible without MediaPipe.
    from app import BackgroundVideo, PersonSegmenter, resize_cover
    from detector import YuNetDetector

    p = argparse.ArgumentParser(description='QuietFrame — timeline-corrected privacy guard')
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--background', required=True)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=360)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--max-missed', type=int, default=3,
                   help='Hold for this many missed SOURCE video frames, not processed iterations')
    p.add_argument('--min-iou', type=float, default=.10)
    p.add_argument('--max-center-distance', type=float, default=.85)
    p.add_argument('--max-frames', type=int, default=150, help='Stop after N processed frames; 0 means unlimited')
    p.add_argument('--no-loop-background', action='store_true')
    p.add_argument('--no-display', action='store_true', help='Avoid GUI/display overhead')
    p.add_argument('--save-output', action='store_true', help='Save the final protected output MP4')
    p.add_argument('--output-dir', default='results/integrated_tracking_v2')
    args = p.parse_args()
    if args.width < 64 or args.height < 64 or args.threads < 1 or args.max_missed < 0 or args.max_frames < 0:
        p.error('Invalid width/height/threads/max-missed/max-frames')

    cv2.setNumThreads(args.threads)
    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        raise RuntimeError('Cannot open webcam; try --camera 1')

    bg = None
    segmenter = None
    video_writer = None
    try:
        bg = BackgroundVideo(args.background, loop=not args.no_loop_background)
        detector = YuNetDetector(args.width, args.height)
        segmenter = PersonSegmenter()
        tracker = TemporalPrivacyGuardV2(
            max_missed=args.max_missed,
            min_iou=args.min_iou,
            max_center_distance=args.max_center_distance
        )

        outdir = Path(args.output_dir)
        outdir.mkdir(parents=True, exist_ok=True)
        csv_file = outdir / f'session_tracking_v2_{datetime.now():%Y%m%d_%H%M%S}.csv'
        if args.save_output:
            video_file = outdir / 'quietframe_tracking_v2_protected.mp4'
            video_writer = cv2.VideoWriter(
                str(video_file), cv2.VideoWriter_fourcc(*'mp4v'),
                15, (args.width, args.height)
            )
            if not video_writer.isOpened():
                raise RuntimeError(f'Could not open video writer: {video_file}')
            print(f'Protected MP4: {video_file} (15 FPS container playback, not measured processing FPS)')

        if not args.no_display:
            cv2.namedWindow('LOCAL CAMERA PREVIEW - NEVER STREAM', cv2.WINDOW_NORMAL)
            cv2.namedWindow('QUIETFRAME PROTECTED OUTPUT', cv2.WINDOW_NORMAL)

        proc = psutil.Process()
        proc.cpu_percent(None)
        previous_bg_index = None
        previous_epoch = None
        cached_bg = None
        cached_faces = []
        cached_tracks = []
        cached_detector_failed = False
        previous_end = None
        smooth_fps = None
        count = 0
        pending_manual_restart = False
        # Start background playback after models initialize, avoiding startup drift.
        bg.reset()
        print('\nQ or ESC = quit; R = restart background (resets face tracks)')
        print(f'Temporal hold: {args.max_missed} source frames at {bg.fps:.2f} source FPS')

        with csv_file.open('w', newline='', encoding='utf-8') as csv_handle:
            writer = csv.DictWriter(csv_handle, fieldnames=OLD_COLUMNS + EXTRA_COLUMNS)
            writer.writeheader()
            while args.max_frames == 0 or count < args.max_frames:
                frame_start = time.perf_counter()
                ok_cam, cam_frame = camera.read()
                if not ok_cam:
                    print('Webcam frame unavailable; stopping.')
                    break
                cam_frame = resize_cover(cam_frame, args.width, args.height)

                bg_read_start = time.perf_counter()
                ok_bg, bg_frame = bg.read()
                if not ok_bg:
                    print('Background video ended; stopping.')
                    break
                bg_frame = resize_cover(bg_frame, args.width, args.height)
                bg_index = bg.current_index
                epoch = video_epoch(bg, bg_read_start)

                looped = (
                    previous_bg_index is not None and
                    (bg_index < previous_bg_index or
                     (previous_epoch is not None and epoch > previous_epoch))
                )
                reason = 'manual_restart' if pending_manual_restart else ''
                pending_manual_restart = False
                if looped:
                    tracker.reset()
                    cached_bg = None
                    reason = 'background_loop'

                if previous_bg_index is None or looped:
                    frame_advance = 1
                else:
                    frame_advance = max(0, bg_index - previous_bg_index)

                reused = frame_advance == 0 and cached_bg is not None
                t_detect = time.perf_counter()
                if reused:
                    # Same *source* video frame: do not age the tracks or rerun detection.
                    faces = cached_faces
                    tracks = cached_tracks
                    failed = cached_detector_failed
                    protected_bg = cached_bg
                    detect_ms = track_ms = mask_ms = 0.0
                    detect_end_time = time.perf_counter()
                else:
                    try:
                        faces = detector.detect(bg_frame)
                        if faces is None:
                            raise RuntimeError('Detector returned None')
                        failed = False
                    except Exception as e:
                        faces = []
                        failed = True
                        print(f'PRIVACY FALLBACK: {type(e).__name__}: {e}')
                    detect_end_time = time.perf_counter()
                    detect_ms = (detect_end_time - t_detect) * 1000

                    t_track = time.perf_counter()
                    if failed:
                        tracker.reset()
                        reason = 'detector_exception'
                        tracks = []
                    else:
                        tracks = tracker.update(faces, bg_frame.shape, frame_advance)
                        if tracker.last_reset_due_to_jump:
                            reason = 'source_frame_jump'
                    track_ms = (time.perf_counter() - t_track) * 1000
                    t_mask = time.perf_counter()
                    if failed:
                        # Detector exception: do not display unprotected crowd image.
                        protected_bg = np.full_like(bg_frame, (165, 169, 172))
                    else:
                        # Fully opaque padded rectangles, unlike the older ellipse renderer.
                        protected_bg, _ = protect(bg_frame, tracks, padding=.25)
                    mask_ms = (time.perf_counter() - t_mask) * 1000
                    cached_bg = protected_bg
                    cached_faces = faces
                    cached_tracks = tracks
                    cached_detector_failed = failed

                previous_bg_index = bg_index
                previous_epoch = epoch

                t_segment = time.perf_counter()
                output, seg_ok, fg_coverage = segmenter.composite(cam_frame, protected_bg)
                segmentation_ms = (time.perf_counter() - t_segment) * 1000
                # Do not overstate protection if no background faces were detected.
                if not args.no_display:
                    cv2.putText(output, f'QUIETFRAME | {len(faces)} detected | {len(tracks)} masks',
                                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .50,
                                (245, 245, 245), 1, cv2.LINE_AA)
                    preview = cam_frame.copy()
                    cv2.putText(preview, 'LOCAL CAMERA - DO NOT STREAM', (8,24),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1, cv2.LINE_AA)
                    cv2.imshow('LOCAL CAMERA PREVIEW - NEVER STREAM', preview)
                    cv2.imshow('QUIETFRAME PROTECTED OUTPUT', output)
                if video_writer is not None:
                    video_writer.write(output)

                end = time.perf_counter()
                frame_ms = (end - frame_start) * 1000
                now_fps = 1000 / max(frame_ms, 1e-6) if previous_end is None else 1.0 / max(end-previous_end, 1e-6)
                smooth_fps = now_fps if smooth_fps is None else .85*smooth_fps + .15*now_fps
                previous_end = end

                writer.writerow(dict(
                    frame=count, timestamp=datetime.now().isoformat(), fps_smoothed=round(smooth_fps,2),
                    processing_ms=round(frame_ms,2), detect_ms=round(detect_ms,2),
                    render_ms=round((end-detect_end_time)*1000,2), faces=len(faces),
                    speaker_matched='', process_cpu_percent=proc.cpu_percent(None),
                    process_ram_mb=round(proc.memory_info().rss/1048576,2),
                    segmentation_ms=round(segmentation_ms,2), background_faces=len(faces),
                    foreground_coverage=round(fg_coverage,4), segmentation_ok=int(seg_ok),
                    background_frame_index=bg_index, privacy_track_ms=round(track_ms,3),
                    mask_render_ms=round(mask_ms,3), observed_background_faces=sum(not t.predicted for t in tracks),
                    active_privacy_masks=len(tracks), persisted_privacy_masks=sum(t.predicted for t in tracks),
                    active_track_ids=';'.join(str(t.track_id) for t in tracks),
                    persisted_track_ids=';'.join(str(t.track_id) for t in tracks if t.predicted),
                    privacy_fallback=int(failed), background_frame_advance=frame_advance,
                    background_looped=int(looped), background_reused=int(reused),
                    tracker_reset_reason=reason,
                    skipped_source_frames=max(0,frame_advance-1),
                    suppressed_ghost_tracks=';'.join(map(str,tracker.last_suppressed_track_ids)) if not reused else ''
                ))
                count += 1
                if count % 30 == 0:
                    csv_handle.flush()
                if not args.no_display:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord('q'), ord('Q'), 27):
                        break
                    if key in (ord('r'), ord('R')):
                        bg.reset()
                        tracker.reset()
                        previous_bg_index = None
                        previous_epoch = None
                        cached_bg = None
                        cached_faces = []
                        cached_tracks = []
                        cached_detector_failed = False
                        pending_manual_restart = True
                        print('Background and mask tracks restarted together.')

        print(f'Processed {count} output frames. CSV saved: {csv_file}')
    finally:
        camera.release()
        if bg is not None:
            bg.release()
        if segmenter is not None:
            segmenter.close()
        if video_writer is not None:
            video_writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
