#!/usr/bin/env python3
"""Benchmark one segmentation model on a speaker stream + a separate video background.

Run this script with the selected model's own virtual-environment Python.
It imports that model's existing run.py and reuses its load_model/preprocess/
run_inference/postprocess functions. No original model file is edited.

The model segments ONLY the speaker video. The selected case-study video is a
separate background stream used for blur/replacement composition. This matches
QuietFrame's two-stream design: segmentation preserves the speaker; the privacy
branch separately handles bystanders in the selected background video.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, os, sys, time, statistics
from pathlib import Path
import cv2
import numpy as np


def resize_cover(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = max(width / w, height / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x, y = max(0, (nw-width)//2), max(0, (nh-height)//2)
    return resized[y:y+height, x:x+width]


def load_model_module(model_dir: Path, model_name: str, args):
    model_dir = model_dir.resolve()
    sys.path.insert(0, str(model_dir))
    run_file = model_dir / "run.py"
    if not run_file.is_file():
        raise FileNotFoundError(f"Missing model run.py: {run_file}")
    spec = importlib.util.spec_from_file_location(f"quietframe_model_{model_name.replace('-', '_')}", run_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {run_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Use fixed, CPU-friendly settings and record them in metrics.json.
    if model_name == "modnet":
        module.REF_SIZE = args.modnet_ref_size
    elif model_name == "rvm":
        module.DOWNSAMPLE_RATIO = args.rvm_downsample_ratio
    elif model_name == "deeplabv3-mobilenet":
        module.INPUT_SIZE = args.deeplab_input_size

    # Limit PyTorch threads when the runtime is PyTorch-based.
    try:
        import torch
        torch.set_num_threads(args.threads)
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
    except Exception:
        pass
    try:
        import paddle
        if hasattr(paddle, "set_num_threads"):
            paddle.set_num_threads(args.threads)
    except Exception:
        pass
    cv2.setNumThreads(args.threads)
    predictor = module.load_model()  # each run.py performs its own warm-up
    return module, predictor


def blur_frame(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(w//8, 1), max(h//8, 1)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (7, 7), 0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def composite_speaker(speaker: np.ndarray, alpha: np.ndarray, background: np.ndarray):
    alpha = np.asarray(alpha, dtype=np.float32)
    if alpha.ndim == 3:
        alpha = alpha[..., 0]
    alpha = np.clip(alpha, 0.0, 1.0)
    inv = 1.0 - alpha
    blurred_bg = blur_frame(background)
    blurred = cv2.blendLinear(speaker, blurred_bg, alpha, inv)
    replaced = cv2.blendLinear(speaker, background, alpha, inv)
    mask = cv2.cvtColor((alpha * 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return mask, blurred, replaced


def make_view(speaker, mask, blurred, replaced, model_title, scene, fps, infer_ms, pipeline_ms, panel_height=240):
    h, w = speaker.shape[:2]
    panel_w = int(round(w * panel_height / h))
    labels = [(speaker, "Speaker input"), (mask, "Person mask"), (blurred, "Blurred background"), (replaced, "Video replacement")]
    panels = []
    for image, label in labels:
        panel = cv2.resize(image, (panel_w, panel_height), interpolation=cv2.INTER_AREA)
        cv2.rectangle(panel, (0, 0), (panel_w-1, 30), (18, 20, 24), -1)
        cv2.putText(panel, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245,245,245), 1, cv2.LINE_AA)
        panels.append(panel)
    row = np.hstack(panels)
    header = np.full((54, row.shape[1], 3), 245, dtype=np.uint8)
    title = f"{model_title} | {scene} | {fps:.2f} FPS | infer {infer_ms:.2f} ms | pipeline {pipeline_ms:.2f} ms"
    cv2.putText(header, title[:150], (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25,25,25), 1, cv2.LINE_AA)
    return np.vstack([header, row])


def open_cap(path: Path, label: str):
    if not path.is_file():
        raise FileNotFoundError(f"{label} video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {label} video: {path}")
    return cap


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-folder", type=Path, required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--speaker-video", type=Path, required=True)
    p.add_argument("--background-video", type=Path, required=True)
    p.add_argument("--scene", choices=["ordinary", "reflection", "crowded"], required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--fps", type=float, default=25.0, help="output video FPS")
    p.add_argument("--max-frames", type=int, default=120)
    p.add_argument("--sample-frame", type=int, default=60, help="zero-based frame to save as PNG")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--modnet-ref-size", type=int, default=256)
    p.add_argument("--rvm-downsample-ratio", type=float, default=0.4)
    p.add_argument("--deeplab-input-size", type=int, default=256)
    args = p.parse_args()
    if args.width < 64 or args.height < 64 or args.max_frames < 1 or args.fps <= 0:
        p.error("Invalid dimensions, frame count or output FPS")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    module, predictor = load_model_module(args.model_folder, args.model_name, args)
    speaker_cap = open_cap(args.speaker_video, "speaker")
    bg_cap = open_cap(args.background_video, "background")
    speaker_source_fps = float(speaker_cap.get(cv2.CAP_PROP_FPS) or 0.0)
    background_source_fps = float(bg_cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if speaker_source_fps > 0 and background_source_fps > 0 and abs(speaker_source_fps-background_source_fps) > 0.5:
        print(f"WARNING: speaker FPS ({speaker_source_fps:.3f}) differs from background FPS ({background_source_fps:.3f}); frames are paired by decoded frame index. Convert both clips to a common FPS before final paper measurements if synchronization matters.")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    mask_path = args.output_dir / "mask.mp4"
    blur_path = args.output_dir / "blur.mp4"
    replace_path = args.output_dir / "replace.mp4"
    view_path = args.output_dir / "view.mp4"
    mask_writer = cv2.VideoWriter(str(mask_path), fourcc, args.fps, (args.width, args.height))
    blur_writer = cv2.VideoWriter(str(blur_path), fourcc, args.fps, (args.width, args.height))
    replace_writer = cv2.VideoWriter(str(replace_path), fourcc, args.fps, (args.width, args.height))
    panel_h = 240
    panel_w = int(round(args.width * panel_h / args.height))
    view_writer = cv2.VideoWriter(str(view_path), fourcc, args.fps, (panel_w*4, panel_h+54))
    writers = [mask_writer, blur_writer, replace_writer, view_writer]
    if not all(w.isOpened() for w in writers):
        for w in writers: w.release()
        speaker_cap.release(); bg_cap.release()
        raise RuntimeError("Could not open one or more output MP4 writers. Check the output folder/codecs.")

    frame_rows, infer_times, pipeline_times = [], [], []
    sample_saved = False
    frames = 0
    try:
        while frames < args.max_frames:
            ok_s, raw_speaker = speaker_cap.read()
            ok_b, raw_bg = bg_cap.read()
            if not ok_s or not ok_b:
                break
            speaker = resize_cover(raw_speaker, args.width, args.height)
            background = resize_cover(raw_bg, args.width, args.height)

            frame_t0 = time.perf_counter()
            input_tensor = module.preprocess(speaker)
            infer_t0 = time.perf_counter()
            output = module.run_inference(predictor, input_tensor)
            infer_ms = (time.perf_counter() - infer_t0) * 1000.0
            alpha = module.postprocess(output, speaker.shape)
            mask, blurred, replaced = composite_speaker(speaker, alpha, background)
            pipeline_ms = (time.perf_counter() - frame_t0) * 1000.0
            fps_now = 1000.0 / pipeline_ms if pipeline_ms > 0 else 0.0

            mask_writer.write(mask); blur_writer.write(blurred); replace_writer.write(replaced)
            view = make_view(speaker, mask, blurred, replaced, getattr(module, "MODEL_TITLE", args.model_name),
                             args.scene, fps_now, infer_ms, pipeline_ms)
            view_writer.write(view)
            infer_times.append(infer_ms); pipeline_times.append(pipeline_ms)
            frame_rows.append({"frame": frames, "inference_ms": round(infer_ms, 4),
                               "pipeline_ms": round(pipeline_ms, 4), "instantaneous_fps": round(fps_now, 4)})

            if frames == args.sample_frame and not sample_saved:
                for name, image in [("input", speaker), ("mask", mask), ("blur", blurred), ("replace", replaced)]:
                    cv2.imwrite(str(args.output_dir / f"sample_{name}_f{frames:04d}.png"), image)
                sample_saved = True
            frames += 1
            if frames % 30 == 0:
                print(f"{args.model_name}/{args.scene}: {frames} frames")
    finally:
        speaker_cap.release(); bg_cap.release()
        for w in writers: w.release()

    if frames == 0:
        raise RuntimeError("No paired frames were processed. Check video lengths and paths.")
    avg_fps = frames / (sum(pipeline_times) / 1000.0)
    mean_infer = statistics.mean(infer_times)
    mean_pipeline = statistics.mean(pipeline_times)
    p95_pipeline = float(np.percentile(np.asarray(pipeline_times, dtype=np.float32), 95))
    metrics = {
        "model": args.model_name, "scene": args.scene,
        "speaker_video": str(args.speaker_video.resolve()),
        "background_video": str(args.background_video.resolve()),
        "frames": frames, "resolution": [args.width, args.height], "output_fps": args.fps,
        "speaker_source_fps": speaker_source_fps, "background_source_fps": background_source_fps,
        "frame_pairing": "sequential decoded frame index; source FPS values recorded above",
        "device": "CPU", "threads_requested": args.threads,
        "model_settings": {"modnet_ref_size": args.modnet_ref_size if args.model_name == "modnet" else None,
                           "rvm_downsample_ratio": args.rvm_downsample_ratio if args.model_name == "rvm" else None,
                           "deeplab_input_size": args.deeplab_input_size if args.model_name == "deeplabv3-mobilenet" else None},
        "mean_inference_ms": mean_infer, "mean_pipeline_ms": mean_pipeline,
        "p95_pipeline_ms": p95_pipeline, "average_pipeline_fps": avg_fps,
        "timing_scope": "preprocess + model inference + postprocess + blur/replace compositing; excludes video decode and output encoding",
        "outputs": {"mask_video": str(mask_path.resolve()), "blur_video": str(blur_path.resolve()),
                    "replace_video": str(replace_path.resolve()), "view_video": str(view_path.resolve())}
    }
    with (args.output_dir / "per_frame_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["frame","inference_ms","pipeline_ms","instantaneous_fps"])
        writer.writeheader(); writer.writerows(frame_rows)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("SUMMARY|model={}|scene={}|frames={}|avg_fps={:.4f}|mean_inference_ms={:.4f}|mean_pipeline_ms={:.4f}|p95_pipeline_ms={:.4f}".format(
        args.model_name, args.scene, frames, avg_fps, mean_infer, mean_pipeline, p95_pipeline))
    print(f"Saved outputs to: {args.output_dir.resolve()}")

if __name__ == "__main__":
    main()
