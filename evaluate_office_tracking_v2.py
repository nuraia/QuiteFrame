"""Reproducible offline source-frame-aware privacy evaluation from saved predictions.

Input: experiment2_detectors.py predictions.csv and manually drawn office face GT.
The same detector boxes are replayed through TemporalPrivacyGuardV2 with hold=0/3/5.
Each prediction belongs to its source frame: no webcam timing or decoding in metrics.

Important: geometric rectangular mask coverage proxy only; not proof of anonymity.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from temporal_privacy_v2 import TemporalPrivacyGuardV2


def padded_roi(box, width, height, padding):
    x1, y1, x2, y2 = [int(round(float(x))) for x in box[:4]]
    dx = int(round(max(1, x2-x1) * padding))
    dy = int(round(max(1, y2-y1) * padding))
    a, b, c, d = max(0,x1-dx), max(0,y1-dy), min(width,x2+dx), min(height,y2+dy)
    return (a,b,c,d) if c>a and d>b else None


def union_mask(boxes, width, height, padding):
    mask = np.zeros((height,width), np.bool_)
    for box in boxes:
        rect = padded_roi(box,width,height,padding)
        if rect is None: continue
        x1,y1,x2,y2=rect
        mask[y1:y2,x1:x2]=True
    return mask


def write_csv(path, rows, fields):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args):
    gt=json.loads(args.annotations.read_text(encoding='utf-8'))
    width,height=gt['width'],gt['height']
    frames=gt['annotated_frames']
    source_ids=sorted(int(k) for k in frames)
    if len(source_ids)!=80 or source_ids!=list(range(80)):
        print('NOTE: GT differs from 80 consecutive frames; script uses actual source frame steps.')
    if any(len(frames[str(f)])!=4 for f in source_ids):
        raise ValueError('Expected exactly 4 ordered boxes: actual 0,1 and reflection 2,3')
    predictions=defaultdict(list)
    with args.predictions.open('r',encoding='utf-8-sig',newline='') as file:
        for row in csv.DictReader(file):
            predictions[(row['detector'],int(row['frame']))].append(tuple([int(row[k]) for k in ('x1','y1','x2','y2')]+[float(row['score'])]))
    detectors=sorted({k[0] for k in predictions})
    all_faces=[]; per_frames=[]; summaries=[]
    args.output.mkdir(parents=True,exist_ok=True)
    for detector in detectors:
        for hold in args.holds:
            guard=TemporalPrivacyGuardV2(max_missed=hold,min_iou=args.min_iou,max_center_distance=args.max_center_distance)
            previous_frame=None
            for frame_id in source_ids:
                detections=predictions[(detector,frame_id)]
                advance=1 if previous_frame is None else frame_id-previous_frame
                tracks=guard.update(detections,(height,width,3),frame_advance=advance)
                previous_frame=frame_id
                protected=union_mask([t.box for t in tracks],width,height,args.padding)
                gt_bxs=frames[str(frame_id)]
                gt_mask=union_mask(gt_bxs,width,height,0)
                overmask_frac=float((protected & ~gt_mask).mean())
                persisted=sum(int(t.predicted) for t in tracks)
                covered=[]
                for face_index,(x1,y1,x2,y2) in enumerate(gt_bxs):
                    cov=float(protected[y1:y2,x1:x2].mean())
                    exposed=int(cov < args.coverage_threshold)
                    all_faces.append(dict(detector=detector,hold=hold,frame=frame_id,face_index=face_index,
                                          face_type='actual' if face_index<2 else 'reflection',
                                          coverage_fraction=round(cov,6),exposed_at_95=exposed))
                    covered.append(cov)
                per_frames.append(dict(detector=detector,hold=hold,frame=frame_id,
                                        detections=len(detections),active_masks=len(tracks),persisted_masks=persisted,
                                        suppressed_ghosts=len(guard.last_suppressed_track_ids),
                                        exposed_faces_at_95=sum(v < args.coverage_threshold for v in covered),
                                        mean_coverage_fraction=round(float(np.mean(covered)),6),
                                        overmasked_area_outside_gt_fraction=round(overmask_frac,6)))
            sub=[r for r in all_faces if r['detector']==detector and r['hold']==hold]
            fs=[r for r in per_frames if r['detector']==detector and r['hold']==hold]
            for category in ('actual','reflection','all'):
                rows=sub if category=='all' else [r for r in sub if r['face_type']==category]
                count=len(rows)
                exposed=sum(r['exposed_at_95'] for r in rows)
                summaries.append(dict(detector=detector,hold=hold,face_type=category,gt_instances=count,
                                      exposed_at_95=exposed,exposure_percent=round(100*exposed/count,2),
                                      mean_coverage_percent=round(100*np.mean([r['coverage_fraction'] for r in rows]),2),
                                      predicted_mask_instances=sum(r['persisted_masks'] for r in fs),
                                      suppressed_ghost_instances=sum(r['suppressed_ghosts'] for r in fs),
                                      mean_overmask_percent=round(100*np.mean([r['overmasked_area_outside_gt_fraction'] for r in fs]),3)))
    pairs=[]
    bykey={(r['detector'],r['frame'],r['face_index'],r['hold']):r for r in all_faces}
    for detector in detectors:
        for frame in source_ids:
            for face_index in range(4):
                record={'detector':detector,'frame':frame,'face_index':face_index,
                        'face_type':'actual' if face_index<2 else 'reflection'}
                for hold in args.holds:
                    r=bykey[(detector,frame,face_index,hold)]
                    record[f'exposed_hold_{hold}']=r['exposed_at_95']
                    record[f'coverage_hold_{hold}']=r['coverage_fraction']
                if 0 in args.holds and 5 in args.holds:
                    record['rescued_0_to_5']=int(record['exposed_hold_0']==1 and record['exposed_hold_5']==0)
                    record['worsened_0_to_5']=int(record['exposed_hold_0']==0 and record['exposed_hold_5']==1)
                pairs.append(record)
    write_csv(args.output/'tracking_v2_summary.csv',summaries,list(summaries[0]))
    write_csv(args.output/'tracking_v2_per_face.csv',all_faces,list(all_faces[0]))
    write_csv(args.output/'tracking_v2_per_frame.csv',per_frames,list(per_frames[0]))
    write_csv(args.output/'tracking_v2_paired.csv',pairs,list(pairs[0]))
    (args.output/'tracking_v2_metadata.json').write_text(json.dumps({
        'method':'Saved detector predictions replayed in consecutive annotated SOURCE frame order via TemporalPrivacyGuardV2',
        'source_predictions':str(args.predictions),'annotations':str(args.annotations),
        'frame_ids':source_ids,'detectors':detectors,'holds':args.holds,'padding':args.padding,
        'coverage_threshold':args.coverage_threshold,'min_iou':args.min_iou,
        'max_center_distance':args.max_center_distance,
        'caveat':'Masks are modeled as fully opaque padded bounding rectangles; no actual video frames, webcam, encoder, or latency evaluation. All face instances are repeated video-frame observations, not independent persons. Not proof of anonymization.'},indent=2),encoding='utf-8')
    print('\nDETECTOR  HOLD  TYPE       GT    EXPOSED   EXPOSURE%  COVERAGE%  PERSISTED')
    for s in summaries:
        print(f"{s['detector']:9} {s['hold']:4}  {s['face_type']:10} {s['gt_instances']:3}   {s['exposed_at_95']:5}     {s['exposure_percent']:7.2f}    {s['mean_coverage_percent']:7.2f}    {s['predicted_mask_instances']:4}")
    print('Saved',args.output.resolve())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',required=True,type=Path)
    parser.add_argument('--annotations',required=True,type=Path)
    parser.add_argument('--output',type=Path,default=Path('results/office_tracking_v2_offline'))
    parser.add_argument('--holds',type=int,nargs='+',default=[0,3,5])
    parser.add_argument('--padding',type=float,default=.25)
    parser.add_argument('--coverage-threshold',type=float,default=.95)
    parser.add_argument('--min-iou',type=float,default=.10)
    parser.add_argument('--max-center-distance',type=float,default=.85)
    args=parser.parse_args()
    evaluate(args)

if __name__=='__main__':main()
