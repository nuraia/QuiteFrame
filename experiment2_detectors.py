"""QuietFrame Experiment 2: annotate background-video faces and compare CPU face detectors.

Compatible with the EXISTING detector.py (YuNetDetector) in the same folder.
It does not modify app.py, detector.py, privacy.py or Experiment 1.

1) annotate --background assets/background/crowd.mp4 --annotations results/face_gt.json
2) evaluate --background ... --annotations ... --detectors yunet blazeface haar

Ground truth is collected independently, using manually drawn bounding boxes.
ROI coverage is a *bounding-box proxy*, NOT a privacy guarantee or face-re-ID metric.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def cover(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    ih, iw = frame.shape[:2]
    if iw <= 0 or ih <= 0:
        raise ValueError('Empty frame')
    scale = max(width / iw, height / ih)
    nw, nh = max(width, round(iw * scale)), max(height, round(ih * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x = (nw - width) // 2
    y = (nh - height) // 2
    return resized[y:y + height, x:x + width]


def load_sample_frames(path: Path, width: int, height: int, max_frames: int, every: int) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'Unable to open background video: {path}')
    sample = {}
    try:
        for i in range(max_frames):
            ok, frame = cap.read()
            if not ok:
                break
            if i % every == 0:
                sample[i] = cover(frame, width, height)
    finally:
        cap.release()
    if not sample:
        raise RuntimeError('No sampled frames. Check background video.')
    return sample


def save_gt(path: Path, metadata: dict, labels: dict[int, list[list[int]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata)
    payload['annotated_frames'] = {str(k): v for k, v in sorted(labels.items())}
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def run_annotate(args, frames: dict[int, np.ndarray], source_hash: str) -> None:
    path = args.annotations
    meta = {
        'format': 'quietframe_background_face_gt_v1',
        'source_sha256': source_hash,
        'source_file': str(args.background.resolve()),
        'width': args.width, 'height': args.height,
        'max_frames': args.frames, 'sample_every': args.sample_every,
        'annotation_type': 'axis_aligned_visible_face_boxes',
        'last_updated': datetime.now().isoformat(),
    }
    labels: dict[int, list[list[int]]] = {}
    if path.exists():
        prior = json.loads(path.read_text(encoding='utf-8'))
        for prop in ('source_sha256', 'width', 'height'):
            if prior.get(prop) != meta[prop]:
                raise ValueError(f'Existing annotations differ on {prop}. Use the original clip/settings.')
        labels = {int(k): v for k, v in prior.get('annotated_frames', {}).items()}
        print(f'Resuming {len(labels)} previously annotated frames')

    keys = list(frames)
    window = 'GT LABELS (LOCAL ONLY) | drag bbox | N next | U undo | C clear | Q save/quit'
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    current = {'frame': None, 'rectangles': [], 'start': None, 'preview': None}

    def mouse(event, x, y, flags, param):
        w, h = args.width, args.height
        x, y = max(0, min(w-1, x)), max(0, min(h-1, y))
        if event == cv2.EVENT_LBUTTONDOWN:
            current['start'] = (x, y)
            current['preview'] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and current['start'] is not None:
            current['preview'] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and current['start'] is not None:
            a, b = current['start']
            x1, y1, x2, y2 = min(a,x), min(b,y), max(a,x)+1, max(b,y)+1
            if x2-x1 >= 5 and y2-y1 >= 5:
                current['rectangles'].append([x1,y1,x2,y2])
            current['start'] = None
            current['preview'] = None

    cv2.setMouseCallback(window, mouse)
    pos = next((i for i, frame_id in enumerate(keys) if frame_id not in labels), len(keys))
    if pos == len(keys):
        cv2.destroyWindow(window)
        print(f'All {len(keys)} frames are already annotated: {path}')
        return
    try:
        while pos < len(keys):
            frame_id = keys[pos]
            if current['frame'] != frame_id:
                current.update(frame=frame_id, rectangles=[list(b) for b in labels.get(frame_id, [])], start=None, preview=None)

            base = frames[frame_id].copy()
            for i, (x1,y1,x2,y2) in enumerate(current['rectangles']):
                cv2.rectangle(base, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(base,str(i+1),(x1,max(14,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
            if current['start'] is not None and current['preview'] is not None:
                cv2.rectangle(base,current['start'],current['preview'],(0,220,255),1)
            overlay = base.copy()
            cv2.rectangle(overlay,(0,0),(args.width,47),(18,18,18),-1)
            base = cv2.addWeighted(overlay,.62,base,.38,0)
            cv2.putText(base,f'Frame {frame_id} | {pos+1}/{len(keys)} | faces {len(current["rectangles"])}',
                        (8,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
            cv2.putText(base,'DRAG each face | N=save+next | U=undo | C=clear | Q=save+quit',
                        (8,37),cv2.FONT_HERSHEY_SIMPLEX,.39,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(window,base)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord('u'),ord('U')) and current['rectangles']:
                current['rectangles'].pop()
            elif key in (ord('c'),ord('C')):
                current['rectangles'] = []
            elif key in (ord('n'),ord('N'),32,13):
                labels[frame_id] = [list(b) for b in current['rectangles']]
                meta['last_updated'] = datetime.now().isoformat()
                save_gt(path,meta,labels)
                pos += 1
                current['frame'] = None
            elif key in (ord('q'),ord('Q'),27):
                labels[frame_id] = [list(b) for b in current['rectangles']]
                save_gt(path,meta,labels)
                break
    finally:
        cv2.destroyWindow(window)
    total = sum(len(v) for v in labels.values())
    print(f'Saved {len(labels)} annotated frames with {total} face boxes: {path}')
    if len(labels) < len(frames):
        print('Partial annotation saved. Re-run annotate to resume.')


def iou(a,b):
    x1,y1,x2,y2=max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/max(1,area_a+area_b-inter)


def match_boxes(gt, preds, threshold=0.5):
    cand = sorted(((iou(g[:4],p[:4]),gi,pi) for gi,g in enumerate(gt)
                  for pi,p in enumerate(preds)),reverse=True)
    gt_used, pred_used, matched_ious = set(),set(),[]
    for overlap, gi, pi in cand:
        if overlap < threshold: break
        if gi not in gt_used and pi not in pred_used:
            gt_used.add(gi); pred_used.add(pi); matched_ious.append(overlap)
    return len(gt_used),len(preds)-len(pred_used),len(gt)-len(gt_used),matched_ious


def padded(face, width, height, fraction):
    x1,y1,x2,y2=map(int,face[:4])
    dx,dy=round((x2-x1)*fraction),round((y2-y1)*fraction)
    return max(0,x1-dx),max(0,y1-dy),min(width,x2+dx),min(height,y2+dy)


def bbox_coverage(gt_box, pred_boxes, width, height, padding):
    """Fraction of GT rectangle overlapped by union of predicted padded rectangles."""
    x1,y1,x2,y2=gt_box[:4]
    x1,y1=max(0,int(x1)),max(0,int(y1))
    x2,y2=min(width,int(x2)),min(height,int(y2))
    if x2<=x1 or y2<=y1: return 0.0
    covered=np.zeros((y2-y1,x2-x1),dtype=np.uint8)
    for face in pred_boxes:
        a,b,c,d=padded(face,width,height,padding)
        a,b,c,d=max(a,x1),max(b,y1),min(c,x2),min(d,y2)
        if c>a and d>b:
            covered[b-y1:d-y1,a-x1:c-x1]=1
    return float(covered.mean())


class YuNet:
    def __init__(self,width,height,score):
        from detector import YuNetDetector
        self.model=YuNetDetector(width,height,score_threshold=score)
    def detect(self,frame):
        return self.model.detect(frame)
    def close(self):pass


class BlazeFace:
    def __init__(self,width,height,score):
        try: import mediapipe as mp
        except ImportError as e: raise RuntimeError('Install mediapipe==0.10.21 to test BlazeFace') from e
        if not hasattr(mp,'solutions') or not hasattr(mp.solutions,'face_detection'):
            raise RuntimeError('BlazeFace requires MediaPipe legacy solutions API (0.10.21)')
        self.model=mp.solutions.face_detection.FaceDetection(model_selection=1,min_detection_confidence=score)
    def detect(self,frame):
        h,w=frame.shape[:2]
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        rgb.flags.writeable=False
        result=self.model.process(rgb)
        faces=[]
        for item in (result.detections or []):
            bb=item.location_data.relative_bounding_box
            x1,y1=int(bb.xmin*w),int(bb.ymin*h)
            x2,y2=int((bb.xmin+bb.width)*w),int((bb.ymin+bb.height)*h)
            x1,y1=max(0,x1),max(0,y1)
            x2,y2=min(w,x2),min(h,y2)
            if x2>x1 and y2>y1:
                score=float(item.score[0]) if item.score else -1.0
                faces.append((x1,y1,x2,y2,score))
        return faces
    def close(self):self.model.close()


class Haar:
    def __init__(self,width,height,score):
        path=cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.model=cv2.CascadeClassifier(path)
        if self.model.empty(): raise RuntimeError(f'Cannot load Haar cascade: {path}')
    def detect(self,frame):
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        boxes=self.model.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5,minSize=(20,20))
        return [(int(x),int(y),int(x+w),int(y+h),-1.) for x,y,w,h in boxes]
    def close(self):pass


def metric_summary(name,frames,ground,results,latencies,padding,width,height,io_thresh):
    tp=fp=fn=0; overlaps=[]; coverages=[]
    for k in frames:
        gt=ground[k]; pred=results[k]
        t,f,n,m=match_boxes(gt,pred,io_thresh)
        tp+=t; fp+=f; fn+=n; overlaps+=m
        coverages.extend(bbox_coverage(b,pred,width,height,padding) for b in gt)
    precision=tp/(tp+fp) if tp+fp else 0.0
    recall=tp/(tp+fn) if tp+fn else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    arr=np.array(latencies,dtype=float)
    return {
        'detector':name,'annotated_frames':len(frames),'gt_face_boxes':sum(len(ground[k]) for k in frames),
        'predicted_boxes':sum(len(results[k]) for k in frames),'TP':tp,'FP':fp,'FN':fn,
        'precision':round(precision,4),'recall':round(recall,4),'f1':round(f1,4),
        'mean_matched_iou':round(float(np.mean(overlaps)),4) if overlaps else '',
        'mean_gt_box_coverage_proxy':round(float(np.mean(coverages)),4) if coverages else '',
        'gt_box_coverage_ge95_rate':round(float(np.mean(np.asarray(coverages)>=.95)),4) if coverages else '',
        'mean_detect_ms':round(float(arr.mean()),3),
        'p50_detect_ms':round(float(np.percentile(arr,50)),3),
        'p95_detect_ms':round(float(np.percentile(arr,95)),3),
        'detector_only_fps_equivalent':round(1000/float(arr.mean()),2) if float(arr.mean())>0 else '',
    }


def run_evaluate(args,frames:dict[int,np.ndarray],source_hash:str):
    if not args.annotations.exists():
        raise FileNotFoundError(f'No annotations: {args.annotations}. Run --mode annotate first.')
    labels=json.loads(args.annotations.read_text(encoding='utf-8'))
    if labels.get('source_sha256')!=source_hash:
        raise ValueError('Background MP4 SHA-256 differs from the annotated video.')
    if labels.get('width')!=args.width or labels.get('height')!=args.height:
        raise ValueError('Resolution differs from annotations. Use the same --width and --height.')
    gt={int(k):v for k,v in labels.get('annotated_frames',{}).items()}
    ids=[k for k in frames if k in gt]
    if not ids:raise ValueError('No matching annotated frames.')
    for frame_id in ids:
        for box in gt[frame_id]:
            if len(box)!=4 or box[2]<=box[0] or box[3]<=box[1]:
                raise ValueError(f'Invalid annotation at frame {frame_id}: {box}')
    if len(ids)<len(frames):
        print(f'WARNING: only {len(ids)}/{len(frames)} frames are annotated. Using completed annotations only.')

    args.output.mkdir(parents=True,exist_ok=True)
    factories={'yunet':YuNet,'blazeface':BlazeFace,'haar':Haar}
    all_metrics=[]
    with (args.output/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        pw=csv.writer(f)
        pw.writerow(['detector','frame','x1','y1','x2','y2','score'])
        for name in args.detectors:
            detector=factories[name](args.width,args.height, args.yunet_threshold if name=='yunet' else args.blazeface_threshold)
            results={};latencies=[]
            try:
                for k in ids[:min(args.warmup,len(ids))]:
                    detector.detect(frames[k])
                for repeat in range(args.repeats):
                    for k in ids:
                        t0=time.perf_counter()
                        found=detector.detect(frames[k])
                        duration_ms=(time.perf_counter()-t0)*1000
                        latencies.append(duration_ms)
                        if repeat==0:
                            results[k]=found
                            for b in found:
                                pw.writerow([name,k,*list(b[:4]),round(float(b[4]),5)])
            finally:
                detector.close()
            metrics=metric_summary(name,ids,gt,results,latencies,args.padding,args.width,args.height,args.iou_threshold)
            all_metrics.append(metrics)
            print(f"{name:10s} P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
                  f"F1={metrics['f1']:.3f} detect={metrics['mean_detect_ms']:.1f} ms "
                  f"GT box coverage={metrics['mean_gt_box_coverage_proxy']}")

            for k in ids[:args.previews]:
                view=frames[k].copy()
                for x1,y1,x2,y2 in gt[k]:
                    cv2.rectangle(view,(x1,y1),(x2,y2),(0,255,0),2)
                for b in results[k]:
                    x1,y1,x2,y2=map(int,b[:4])
                    cv2.rectangle(view,(x1,y1),(x2,y2),(0,0,255),2)
                cv2.putText(view,'GREEN=GT  RED=DETECTOR',(6,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),2)
                cv2.imwrite(str(args.output/f'{name}_frame_{k:04d}.png'),view)
    with (args.output/'detector_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_metrics[0]))
        writer.writeheader();writer.writerows(all_metrics)
    meta={
        'experiment':'QuietFrame Experiment 2: manual ground-truth face detection comparison',
        'timestamp':datetime.now().isoformat(),
        'background_video_sha256':source_hash,'background_path':str(args.background.resolve()),
        'annotation_path':str(args.annotations.resolve()),'annotation_sha256':sha256(args.annotations),
        'resolution':[args.width,args.height],'frames_evaluated':ids,
        'model_order':args.detectors,'repeats_timing':args.repeats,
        'warmup_images':args.warmup,'opencv':cv2.__version__,'platform':platform.platform(),
        'cpu_threads_opencv':args.threads,'iou_matching_threshold':args.iou_threshold,
        'roi_padding':args.padding,'yunet_score_threshold':args.yunet_threshold,
        'blazeface_score_threshold':args.blazeface_threshold,
        'haar_parameters':'scaleFactor=1.1 minNeighbors=5 minSize=(20,20)',
        'limitations':[
            'Ground truth consists of manually labeled face boxes in one crowd video, not a diverse dataset.',
            'Box overlap and ROI coverage are geometric proxies, NOT measured face recognizability or guaranteed privacy.',
            'Detectors have different score conventions/thresholds and are not calibrated to equal precision.',
            'Detection-only timing excludes video decoding, compositing, segmentation, and encoding.',
            'Frames from the same video are temporally correlated; do not treat as independent human subjects.'
        ]
    }
    (args.output/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(f'\nSaved detector comparison: {args.output / "detector_comparison.csv"}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',required=True,choices=['annotate','evaluate'])
    p.add_argument('--background',type=Path,required=True)
    p.add_argument('--annotations',type=Path,default=Path('results/face_gt.json'))
    p.add_argument('--output',type=Path,default=Path('results/experiment2'))
    p.add_argument('--width',type=int,default=640)
    p.add_argument('--height',type=int,default=360)
    p.add_argument('--frames',type=int,default=150,help='Input frame range, starting from frame zero')
    p.add_argument('--sample-every',type=int,default=5,help='Annotation: sample one frame in every N')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--detectors',nargs='+',choices=['yunet','blazeface','haar'],default=['yunet','blazeface','haar'])
    p.add_argument('--yunet-threshold',type=float,default=0.65)
    p.add_argument('--blazeface-threshold',type=float,default=0.5)
    p.add_argument('--iou-threshold',type=float,default=0.5)
    p.add_argument('--padding',type=float,default=0.25)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--previews',type=int,default=3)
    args=p.parse_args()
    if not args.background.is_file():p.error(f'No background video: {args.background}')
    if args.width<64 or args.height<64 or args.frames<1 or args.sample_every<1 or args.threads<1:
        p.error('Invalid size/frames/sample interval/threads')
    if args.repeats<1 or args.warmup<0 or args.previews<0 or not 0<=args.padding<=1:
        p.error('Invalid repeats/warmup/previews/padding')
    if not 0<args.iou_threshold<=1:
        p.error('IoU threshold must be in (0,1]')
    if len(set(args.detectors))!=len(args.detectors):p.error('Duplicate detector names')
    cv2.setNumThreads(args.threads)
    print('Reading/resizing sampled frames once (decode excluded from detector timings)...')
    source_hash=sha256(args.background)
    frames=load_sample_frames(args.background,args.width,args.height,args.frames,args.sample_every)
    print(f'{len(frames)} frame samples ready; background SHA256={source_hash[:16]}...')
    if args.mode=='annotate':run_annotate(args,frames,source_hash)
    else:run_evaluate(args,frames,source_hash)

if __name__=='__main__':main()
