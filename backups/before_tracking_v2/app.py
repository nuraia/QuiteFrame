
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil
import mediapipe as mp

from detector import YuNetDetector
from privacy import mask_all_faces

from temporal_privacy import TemporalPrivacyGuard


def resize_cover(frame, width, height):
    """Resize while preserving aspect ratio and center-crop."""
    h, w = frame.shape[:2]

    scale = max(width / w, height / h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        frame,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )

    x = (new_w - width) // 2
    y = (new_h - height) // 2

    return resized[y:y + height, x:x + width]


class BackgroundVideo:

    def __init__(self, path, loop=True):
        self.cap = cv2.VideoCapture(path)

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open background video: {path}")

        self.loop = loop

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(self.fps) or self.fps < 1:
            self.fps = 25.0

        self.total_frames = int(
            self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        self.current_index = -1
        self.last_frame = None
        self.start_time = time.perf_counter()

    def read(self):
        """
        Keep background playback synchronized to elapsed time.
        Skip frames if CPU processing is slower than video FPS.
        """

        target = int(
            (time.perf_counter() - self.start_time) * self.fps
        )

        if self.total_frames > 0:

            if self.loop:
                target %= self.total_frames

            elif target >= self.total_frames:
                return False, None

        # Restart video when target wraps around.
        if target < self.current_index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.current_index = -1
            self.last_frame = None

        while self.current_index < target:

            ok, frame = self.cap.read()

            if not ok:

                if not self.loop:
                    return False, None

                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.current_index = -1
                continue

            self.current_index += 1
            self.last_frame = frame

        if self.last_frame is None:
            return False, None

        return True, self.last_frame.copy()

    def reset(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.current_index = -1
        self.last_frame = None
        self.start_time = time.perf_counter()

    def release(self):
        self.cap.release()


def enhance_foreground(frame):
    """
    Mild image enhancement.
    Does not generate or reconstruct facial features.
    """

    # Improve local brightness and contrast
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=1.3,
        tileGridSize=(8, 8)
    )

    l_channel = clahe.apply(l_channel)

    enhanced = cv2.cvtColor(
        cv2.merge((l_channel, a_channel, b_channel)),
        cv2.COLOR_LAB2BGR
    )

    # Mild sharpening
    blurred = cv2.GaussianBlur(
        enhanced,
        (0, 0),
        1.0
    )

    sharpened = cv2.addWeighted(
        enhanced,
        1.15,
        blurred,
        -0.15,
        0
    )

    return sharpened


class PersonSegmenter:

    def __init__(self):
        self.model = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        )

    def composite(self, webcam_frame, background_frame):

        rgb = cv2.cvtColor(
            webcam_frame,
            cv2.COLOR_BGR2RGB
        )

        result = self.model.process(rgb)

        if result.segmentation_mask is None:
            return background_frame.copy(), False, 0.0

        mask = result.segmentation_mask.astype(np.float32)

        mask = cv2.resize(
            mask,
            (webcam_frame.shape[1], webcam_frame.shape[0])
        )

        # Remove weak background classifications.
        alpha = np.clip((mask - 0.25) / 0.55, 0.0, 1.0)

        # Smooth the boundary around hair and shoulders.
        alpha = cv2.GaussianBlur(alpha, (7, 7), 0)

        alpha = np.clip(alpha, 0.0, 1.0)

        # A nearly empty mask indicates segmentation failure.
        if float(alpha.max()) < 0.05:
            return background_frame.copy(), False, 0.0

        alpha = alpha[:, :, np.newaxis]

        # Enhance only the live speaker
        enhanced_frame = enhance_foreground(webcam_frame)

        foreground = enhanced_frame.astype(np.float32)
        background = background_frame.astype(np.float32)

        output = (
            foreground * alpha +
            background * (1.0 - alpha)
        )

        output = np.clip(output, 0, 255).astype(np.uint8)

        coverage = float(np.mean(alpha))

        return output, True, coverage

    def close(self):
        self.model.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--camera", type=int, default=0
    )

    parser.add_argument(
        "--background",
        type=str,
        required=True,
        help="Path to background MP4"
    )

    parser.add_argument(
        "--no-loop-background",
        action="store_true"
    )

    parser.add_argument(
        "--width", type=int, default=1280
    )

    parser.add_argument(
        "--height", type=int, default=720
    )

    parser.add_argument(
        "--threads", type=int, default=2
    )
    
    parser.add_argument(
        "--max-missed",
        type=int,
        default=3,
        help="Number of missed frames to preserve face masks"
    )

    parser.add_argument(
        "--min-iou",
        type=float,
        default=0.10
    )

    parser.add_argument(
        "--max-center-distance",
        type=float,
        default=0.85
    )

    args = parser.parse_args()

    cv2.setNumThreads(args.threads)

    width = args.width
    height = args.height

    # Webcam
    camera = cv2.VideoCapture(
        args.camera,
        cv2.CAP_DSHOW
    )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Request autofocus where supported
    camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    actual_width = int(
        camera.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    actual_height = int(
        camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    print(
        f"Requested resolution: {width}x{height}"
    )

    print(
        f"Actual webcam resolution: "
        f"{actual_width}x{actual_height}"
    )

    if not camera.isOpened():
        raise RuntimeError("Cannot open webcam.")

    # Background video
    background = BackgroundVideo(
        args.background,
        loop=not args.no_loop_background
    )

    # Existing YuNet detector
    detector = YuNetDetector(width, height)

    # Temporal privacy protection
    privacy_guard = TemporalPrivacyGuard(
        max_missed=args.max_missed,
        min_iou=args.min_iou,
        max_center_distance=args.max_center_distance
    )
    
    # MediaPipe foreground segmentation
    segmenter = PersonSegmenter()

    preview_window = "LOCAL CAMERA PREVIEW - NEVER STREAM"
    output_window = "QUIETFRAME PROTECTED OUTPUT"

    cv2.namedWindow(preview_window, cv2.WINDOW_NORMAL)
    cv2.namedWindow(output_window, cv2.WINDOW_NORMAL)

    logdir = Path(__file__).resolve().parent / "logs"
    logdir.mkdir(exist_ok=True)

    logfile = logdir / (
        f"session_{datetime.now():%Y%m%d_%H%M%S}.csv"
    )

    process = psutil.Process()
    process.cpu_percent(None)

    last_time = time.perf_counter()
    fps = 0.0
    frame_number = 0

    print("\nQuietFrame foreground/background mode started.")
    print("R = restart background video")
    print("Q = quit")

    try:

        with logfile.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            # Original benchmark columns retained.
            writer.writerow([
                "frame",
                "timestamp",
                "fps_smoothed",
                "processing_ms",
                "detect_ms",
                "render_ms",
                "faces",
                "speaker_matched",
                "process_cpu_percent",
                "process_ram_mb",
                "segmentation_ms",
                "background_faces",
                "foreground_coverage",
                "segmentation_ok",
                "background_frame_index",
                "privacy_track_ms",
                "mask_render_ms",
                "observed_background_faces",
                "active_privacy_masks",
                "persisted_privacy_masks",
                "active_track_ids",
                "persisted_track_ids",
                "privacy_fallback"
            ])

            while True:

                t0 = time.perf_counter()

                # 1. Read live webcam
                cam_ok, webcam_frame = camera.read()

                if not cam_ok:
                    print("Webcam frame unavailable.")
                    break

                webcam_frame = resize_cover(
                    webcam_frame, width, height
                )

                # 2. Read prerecorded background
                bg_ok, background_frame = background.read()

                if not bg_ok:
                    print("Background video ended.")
                    break

                background_frame = resize_cover(
                    background_frame, width, height
                )

                # 3. Detect faces in background video
                td0 = time.perf_counter()

                detector_failed = False

                try:
                    faces = detector.detect(background_frame)

                    if faces is None:
                        raise RuntimeError("Detector returned None")

                except Exception as exc:
                    faces = []
                    detector_failed = True

                    if frame_number % 30 == 0:
                        print(f"PRIVACY FALLBACK: {exc}")

                td1 = time.perf_counter()

                detect_ms = (td1 - td0) * 1000


                # 4. Update temporal privacy tracks
                tt0 = time.perf_counter()

                tracks = privacy_guard.update(
                    faces,
                    background_frame.shape
                )

                tt1 = time.perf_counter()

                track_ms = (tt1 - tt0) * 1000


                # Convert MaskTrack objects into bounding boxes
                # for compatibility with the existing privacy.py
                track_boxes = [
                    (
                        int(round(track.box[0])),
                        int(round(track.box[1])),
                        int(round(track.box[2])),
                        int(round(track.box[3])),
                        track.score if track.score is not None else 0.0
                    )
                    for track in tracks
                ]


                # 5. Apply cartoon masks
                tm0 = time.perf_counter()

                if detector_failed:

                    # Fail closed if detector execution fails.
                    # The speaker will still be composited over this background.
                    masked_background = np.full_like(
                        background_frame,
                        (165, 169, 172)
                    )

                else:

                    masked_background = mask_all_faces(
                        background_frame,
                        track_boxes
                    )

                tm1 = time.perf_counter()

                mask_render_ms = (tm1 - tm0) * 1000

                # 5. Extract live webcam person
                ts0 = time.perf_counter()

                output, segmentation_ok, coverage = (
                    segmenter.composite(
                        webcam_frame,
                        masked_background
                    )
                )

                ts1 = time.perf_counter()

                segmentation_ms = (ts1 - ts0) * 1000

                # 6. Draw information on protected output
                now = time.perf_counter()

                instant_fps = 1.0 / max(
                    0.00001, now - last_time
                )

                last_time = now

                if frame_number == 0:
                    fps = instant_fps
                else:
                    fps = 0.85 * fps + 0.15 * instant_fps

                status = (
                    "FOREGROUND OK"
                    if segmentation_ok
                    else "SEGMENTATION FAILED - FOREGROUND HIDDEN"
                )

                cv2.putText(
                    output,
                    f"QUIETFRAME | FPS {fps:.1f} | "
                    f"BACKGROUND FACES {len(faces)}",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    output,
                    status,
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (220, 230, 220),
                    1,
                    cv2.LINE_AA
                )

                # 7. Local webcam preview
                preview = webcam_frame.copy()

                cv2.putText(
                    preview,
                    "LOCAL CAMERA - NOT FOR STREAMING",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

                cv2.imshow(preview_window, preview)
                cv2.imshow(output_window, output)

                t2 = time.perf_counter()

                processing_ms = (t2 - t0) * 1000
                render_ms = (t2 - td1) * 1000

                writer.writerow([
                    frame_number,
                    datetime.now().isoformat(),
                    round(fps, 2),
                    round(processing_ms, 2),
                    round(detect_ms, 2),
                    round(render_ms, 2),
                    len(faces),
                    "",  # Speaker identity selection not used in this mode.
                    process.cpu_percent(None),
                    round(
                        process.memory_info().rss / 1048576,
                        2
                    ),
                    round(segmentation_ms, 2),
                    len(faces),
                    round(coverage, 4),
                    int(segmentation_ok),
                    background.current_index,
                    round(track_ms, 2),

                    round(mask_render_ms, 2),

                    sum(not t.predicted for t in tracks),

                    len(tracks),

                    sum(t.predicted for t in tracks),

                    ";".join(str(t.track_id) for t in tracks),

                    ";".join(
                        str(t.track_id)
                        for t in tracks
                        if t.predicted
                    ),

                    int(detector_failed)
                
                ])

                if frame_number % 30 == 0:
                    file.flush()

                frame_number += 1

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    break

                if key == ord("r"):
                    background.reset()

    finally:

        camera.release()
        background.release()
        segmenter.close()

        cv2.destroyAllWindows()

        print("\nQuietFrame session ended.")
        print("Benchmark saved:", logfile)


if __name__ == "__main__":
    main()
