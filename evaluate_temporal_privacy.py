"""QuietFrame Step 3: ground-truth geometric coverage evaluation.

Works beside existing run_temporal_step1.py and temporal_privacy.py; does not
modify them. Evaluates hold=0/3/5 with the SAME BlazeFace detections in a
single pass over the background MP4. Annotations come from the existing
experiment2_detectors.py annotation tool (quietframe_background_face_gt_v1).

Metric is face-BOX coverage, NOT proven irreversible anonymization or identity
privacy. The non-GT masking area is an overmasking proxy, not an FP rate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from temporal_privacy import TemporalPrivacyGuard
from run_temporal_step1 import BlazeFaceFullRange, resize_cover, padded_roi


def sha256_file(path: Path) -> str:
    dig = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            dig.update(block)
    return dig.hexdigest()


def load_annotations(path: Path, video_path: Path, width: int, height: int):
    meta = json.loads(path.read_text(encoding='utf-8'))
    if meta.get('format') != 'quietframe_background_face_gt_v1':
        raise ValueError('Unsupported GT schema. Use experiment2_detectors.py --mode annotate.')
    if (meta.get('width'), meta.get('height')) != (width, height):
        raise ValueError('Ground-truth size differs. Keep the original --width and --height.')
    expected = meta.get('source_sha256')
    if not expected or expected.lower() != sha256_file(video_path).lower():
        raise ValueError('Video file SHA256 differs from annotated source. Use the exact same crowd.mp4.')
    annotations = {}
    for key, boxes in meta.get('annotated_frames', {}).items():
        index = int(key)
        if not isinstance(boxes, list):
            raise ValueError(f'Invalid box list for frame {key}')
        clean = []
        for b in boxes:
            if len(b) < 4: raise ValueError(f'Invalid box in frame {key}: {b}')
            x1,y1,x2,y2 = [int(v) for v in b[:4]]
            x1,y1 = max(0,x1),max(0,y1)
            x2,y2 = min(width,x2),min(height,y2)
            if x2 <= x1 or y2 <= y1: raise ValueError(f'Empty GT box in frame {key}: {b}')
            clean.append((x1,y1,x2,y2))
        annotations[index] = clean
    if not annotations:
        raise ValueError('No annotated frames in GT JSON')
    return annotations, meta


def mask_from_boxes(boxes, width, height, padding=0.0):
    binary = np.zeros((height,width), dtype=np.bool_)
    for box in boxes:
        if padding:
            rect = padded_roi(box, width, height, padding)
        else:
            rect = tuple(map(int,box[:4]))
        if rect is None: continue
        x1,y1,x2,y2 = rect
        x1,y1=max(0,x1),max(0,y1)
        x2,y2=min(width,x2),min(height,y2)
        if x2>x1 and y2>y1: binary[y1:y2,x1:x2] = True
    return binary


def evaluate(args, detector=None):
    source=Path(args.background).resolve()
    gt_file=Path(args.annotations).resolve()
    if not source.is_file():raise FileNotFoundError(source)
    if not gt_file.is_file():raise FileNotFoundError(gt_file)
    ground,gt_meta=load_annotations(gt_file,source,args.width,args.height)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened():raise RuntimeError(f'Cannot open video {source}')
    cv2.setNumThreads(args.threads)
    own_detector = detector is None
    if own_detector:detector = BlazeFaceFullRange(args.confidence)
    holds=sorted(set(args.holds))
    guards={k:TemporalPrivacyGuard(max_missed=k,min_iou=args.min_iou,
                                 max_center_distance=args.max_center_distance) for k in holds}
    per_face=[]
    per_frame=[]
    mask_boxes=[]
    hold_time={k:[] for k in holds}
    held_count={k:0 for k in holds}
    detector_times=[]
    n_frames=0
    try:
        for frame_id in range(args.frames):
            ok,frame=cap.read()
            if not ok:break
            frame=resize_cover(frame,args.width,args.height)
            t0=time.perf_counter()
            faces=detector.detect(frame)
            detector_times.append((time.perf_counter()-t0)*1000)
            tracks_by_hold={}
            for hold,guard in guards.items():
                tt=time.perf_counter()
                tracks=guard.update(faces,frame.shape)
                hold_time[hold].append((time.perf_counter()-tt)*1000)
                tracks_by_hold[hold]=tracks
                held_count[hold]+=sum(int(t.predicted) for t in tracks)
                for t in tracks:
                    roi=padded_roi(t.box,args.width,args.height,args.padding)
                    if roi is not None:
                        mask_boxes.append(dict(frame=frame_id,hold=hold,track_id=t.track_id,
                                               predicted=int(t.predicted),missed=t.missed,
                                               x1=roi[0],y1=roi[1],x2=roi[2],y2=roi[3]))
            if frame_id in ground:
                gt_boxes=ground[frame_id]
                gt_union=mask_from_boxes(gt_boxes,args.width,args.height)
                for hold,tracks in tracks_by_hold.items():
                    rects=[t.box for t in tracks]
                    protected=mask_from_boxes(rects,args.width,args.height,args.padding)
                    extraneous=int(np.count_nonzero(protected & ~gt_union))
                    area=protected.size
                    covs=[]
                    for idx,gt in enumerate(gt_boxes):
                        x1,y1,x2,y2=gt
                        coverage=float(np.mean(protected[y1:y2,x1:x2]))
                        covs.append(coverage)
                        per_face.append(dict(frame=frame_id,hold=hold,face_index=idx,
                                             gt_x1=x1,gt_y1=y1,gt_x2=x2,gt_y2=y2,
                                             coverage_fraction=round(coverage,6),
                                             exposed_at_95=int(coverage < args.coverage_threshold)))
                    per_frame.append(dict(frame=frame_id,hold=hold,gt_faces=len(gt_boxes),
                                          detections=len(faces),active_masks=len(tracks),
                                          persisted_masks=sum(int(t.predicted) for t in tracks),
                                          exposed_faces_at_95=sum(int(c < args.coverage_threshold) for c in covs),
                                          mean_coverage_fraction=round(statistics.mean(covs),6) if covs else '',
                                          overmasked_area_outside_gt_fraction=round(extraneous/area,6)))
            n_frames+=1
    finally:
        cap.release()
        if own_detector:detector.close()

    if not n_frames:raise RuntimeError('No frames read')
    selected_frames=sorted(k for k in ground if k<n_frames)
    if not selected_frames:raise ValueError('No annotated frames within --frames range')
    if len(selected_frames)<15:
        print(f'WARNING: Only {len(selected_frames)} annotated frames; more labels are recommended.')
    gaps=[b-a for a,b in zip(selected_frames,selected_frames[1:])]
    consecutive=sum(int(g==1) for g in gaps)
    print(f'GT evaluation frames: {len(selected_frames)}; adjacent frame pairs: {consecutive}')
    if consecutive < 20:
        print('WARNING: Few consecutive labels; annotate at least 30 consecutive frames to assess short gaps.')

    totals={}
    for hold in holds:
        subset=[r for r in per_face if r['hold']==hold]
        per=[r for r in per_frame if r['hold']==hold]
        exposed=sum(r['exposed_at_95'] for r in subset)
        cov_mean=statistics.mean(r['coverage_fraction'] for r in subset) if subset else 0.0
        overmask_mean=statistics.mean(r['overmasked_area_outside_gt_fraction'] for r in per)
        mean_track=statistics.mean(hold_time[hold])
        totals[hold]=dict(hold=hold, frames_decoded=n_frames,
                          annotated_frames=len(selected_frames),gt_face_boxes=len(subset),
                          exposed_face_boxes_at_95=exposed,
                          exposure_rate_at_95=round(exposed/len(subset),6) if subset else '',
                          mean_face_box_coverage=round(cov_mean,6),
                          persisted_mask_instances_all_frames=held_count[hold],
                          mean_tracker_ms=round(mean_track,6),
                          mean_detector_ms_shared=round(statistics.mean(detector_times),4),
                          mean_overmasked_area_outside_gt=round(overmask_mean,6))
    report={x['hold']:x for x in per_face}
    pair_changes=[]
    buckets={hold:{(r['frame'],r['face_index']):r for r in per_face if r['hold']==hold} for hold in holds}
    for key in sorted(buckets[holds[0]]):
        row={'frame':key[0],'face_index':key[1]}
        for hold in holds:
            t=buckets[hold][key]
            row[f'coverage_hold_{hold}']=t['coverage_fraction']
            row[f'exposed_hold_{hold}']=t['exposed_at_95']
        if 0 in holds and 3 in holds:
            row['rescue_0_to_3']=int(buckets[0][key]['exposed_at_95']==1 and buckets[3][key]['exposed_at_95']==0)
            row['worse_0_to_3']=int(buckets[0][key]['exposed_at_95']==0 and buckets[3][key]['exposed_at_95']==1)
        pair_changes.append(row)

    def write(path, rows, default_fields):
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            fields=list(rows[0].keys()) if rows else default_fields
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader();writer.writerows(rows)
    write(output/'privacy_summary.csv', list(totals.values()),['hold'])
    write(output/'privacy_per_face.csv', per_face,['frame','hold'])
    write(output/'privacy_per_frame.csv', per_frame,['frame','hold'])
    write(output/'mask_boxes.csv', mask_boxes,['frame','hold'])
    write(output/'paired_face_changes.csv', pair_changes,['frame','face_index'])
    info=dict(experiment='QuietFrame Step 3: privacy coverage on annotated background video',
              timestamp=datetime.now().isoformat(), background=str(source),
              foreground_used=False, video_sha256=sha256_file(source),
              annotation_sha256=sha256_file(gt_file), annotations=str(gt_file),
              width=args.width,height=args.height,frames_decoded=n_frames,
              annotated_frames=len(selected_frames),adjacent_labeled_pairs=consecutive,
              detector='BlazeFace full-range',model_selection=1,
              confidence=args.confidence, padding=args.padding,holds=holds,
              coverage_threshold=args.coverage_threshold,
              min_iou=args.min_iou,max_center_distance=args.max_center_distance,
              note='Geometric GT-face-box coverage proxy only. Not proof of non-identifiability or legal privacy compliance. Evaluates background video only; no foreground segmentation FPS.')
    (output/'evaluation_metadata.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('\nHold | GT boxes | Exposed (<95% coverage) | Exposure rate | Mean coverage | Held masks')
    for hold in holds:
        r=totals[hold]
        print(f'{hold:4d} | {r["gt_face_boxes"]:8d} | {r["exposed_face_boxes_at_95"]:23d} | {100*r["exposure_rate_at_95"] if r["exposure_rate_at_95"] != "" else float("nan"):11.2f}% | {100*r["mean_face_box_coverage"]:11.2f}% | {r["persisted_mask_instances_all_frames"]:10d}')
    if 0 in holds and 3 in holds:
        print('Face boxes rescued by hold-3 vs hold-0:',sum(r.get('rescue_0_to_3',0) for r in pair_changes))
        print('Face boxes worsened by hold-3 vs hold-0:',sum(r.get('worse_0_to_3',0) for r in pair_changes))
    print('Saved:',output.resolve())
    return totals


def main():
    p=argparse.ArgumentParser(description='Evaluate real face-box privacy coverage for hold-0/3/5 with shared BlazeFace detections.')
    p.add_argument('--background',required=True)
    p.add_argument('--annotations',required=True)
    p.add_argument('--output',default='results/step3_privacy')
    p.add_argument('--frames',type=int,default=60)
    p.add_argument('--width',type=int,default=640)
    p.add_argument('--height',type=int,default=360)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--holds',type=int,nargs='+',default=[0,3,5])
    p.add_argument('--confidence',type=float,default=.50)
    p.add_argument('--padding',type=float,default=.25)
    p.add_argument('--coverage-threshold',type=float,default=.95)
    p.add_argument('--min-iou',type=float,default=.10)
    p.add_argument('--max-center-distance',type=float,default=.85)
    args=p.parse_args()
    if args.frames<1 or args.width<64 or args.height<64 or args.threads<1 or min(args.holds)<0:
        p.error('Invalid frame count, size, threads, or holds.')
    if not (0<=args.confidence<=1 and 0<=args.padding<=1 and 0<args.coverage_threshold<=1):
        p.error('Confidence, padding, or coverage threshold out of range.')
    evaluate(args)


if __name__=='__main__':main()
