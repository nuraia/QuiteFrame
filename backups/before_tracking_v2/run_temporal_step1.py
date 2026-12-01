"""QuietFrame Step 1: visual test for three-frame face-mask persistence.

Use next to temporal_privacy.py in the existing QuietFrame project. It reads ONLY
an already licensed crowd/background MP4 and does not modify the original app.

Examples:
 python run_temporal_step1.py --background assets/background/crowd.mp4 --frames 100 --output results/step1
 python run_temporal_step1.py --background assets/background/crowd.mp4 --frames 100 --drop-start 30 --drop-length 4 --compare --output results/step1_forced

--drop-start/--drop-length inject an ARTIFICIAL detector outage for diagnostics;
never count that stress test as naturally observed detection errors.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from temporal_privacy import TemporalPrivacyGuard, MaskTrack


class BlazeFaceFullRange:
    """MediaPipe 0.10.21 legacy face detection, full-range model_selection=1."""
    def __init__(self, score_threshold: float = 0.50):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError('MediaPipe missing. Use your existing venv: pip install mediapipe==0.10.21') from exc
        if not hasattr(mp, 'solutions') or not hasattr(mp.solutions, 'face_detection'):
            raise RuntimeError('This test uses MediaPipe legacy solutions; install mediapipe==0.10.21')
        self.model = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=score_threshold
        )

    def detect(self, frame: np.ndarray) -> list[tuple[int,int,int,int,float]]:
        h,w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self.model.process(rgb)
        faces = []
        for det in result.detections or []:
            bb = det.location_data.relative_bounding_box
            l = max(0,int(bb.xmin*w))
            t = max(0,int(bb.ymin*h))
            r = min(w,int((bb.xmin+bb.width)*w))
            b = min(h,int((bb.ymin+bb.height)*h))
            if r > l and b > t:
                faces.append((l,t,r,b,float(det.score[0]) if det.score else 0.0))
        return faces

    def close(self):
        self.model.close()


def resize_cover(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    h,w=frame.shape[:2]
    if h <= 0 or w <= 0: raise ValueError('Empty frame')
    factor=max(width/w,height/h)
    nw,nh=max(width,round(w*factor)),max(height,round(h*factor))
    resized=cv2.resize(frame,(nw,nh), interpolation=cv2.INTER_AREA if factor<1 else cv2.INTER_LINEAR)
    ox,oy=(nw-width)//2,(nh-height)//2
    return resized[oy:oy+height,ox:ox+width]


def padded_roi(face, width: int, height: int, fraction: float = .25):
    l,t,r,b=[int(round(v)) for v in face[:4]]
    dx=int(round(max(1,r-l)*fraction));dy=int(round(max(1,b-t)*fraction))
    l,t,r,b=max(0,l-dx),max(0,t-dy),min(width,r+dx),min(height,b+dy)
    return (l,t,r,b) if r>l and b>t else None


def paint_synthetic_avatar(roi: np.ndarray) -> None:
    """Same fully opaque geometric style as the previous benchmark."""
    rh,rw=roi.shape[:2]
    roi[:]=(177,184,189)  # Opaque patch: underlying pixels do not survive.
    cx,cy=rw//2,rh//2
    rx,ry=max(2,int(rw*.37)),max(2,int(rh*.40))
    cv2.ellipse(roi,(cx,cy),(rx,ry),0,0,360,(178,195,201),-1,cv2.LINE_AA)
    cv2.ellipse(roi,(cx,cy),(rx,ry),0,0,360,(107,116,124),2,cv2.LINE_AA)
    cv2.ellipse(roi,(cx,cy-ry//2),(rx,max(2,ry//2)),0,180,360,(111,120,127),-1,cv2.LINE_AA)
    eye_y=cy-max(1,ry//9)
    for x in (cx-max(2,rx//3),cx+max(2,rx//3)):
        cv2.circle(roi,(x,eye_y),max(1,min(rx,ry)//13),(77,88,96),-1,cv2.LINE_AA)
    cv2.ellipse(roi,(cx,cy+ry//4),(max(2,rx//3),max(2,ry//9)),0,0,180,(85,94,102),max(1,min(rw,rh)//50),cv2.LINE_AA)


def protect(frame: np.ndarray, faces, padding: float):
    out=frame.copy()
    h,w=frame.shape[:2]
    regions=[]
    for face in faces:
        rect=padded_roi(face.box if isinstance(face,MaskTrack) else face,w,h,padding)
        if rect is None: continue
        x1,y1,x2,y2=rect
        paint_synthetic_avatar(out[y1:y2,x1:x2])
        regions.append(rect)
    return out,regions


def debug_header(img: np.ndarray, label: str, frame_no: int, detected: int, masks: int, predicted: int, dropout: bool):
    cv2.rectangle(img,(0,0),(img.shape[1]-1,57),(15,17,20),-1)
    cv2.putText(img,label,(10,18),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(img,f'Frame {frame_no} | detections {detected} | masks {masks} | held {predicted}' + (' | FORCED MISS' if dropout else ''),
                (10,43),cv2.FONT_HERSHEY_SIMPLEX,.43,(250,250,250),1,cv2.LINE_AA)


def process_video(args, detector=None) -> Path:
    in_path=Path(args.background)
    if not in_path.is_file():
        raise FileNotFoundError(f'Background clip not found: {in_path}')
    args.output.mkdir(parents=True,exist_ok=True)
    capture=cv2.VideoCapture(str(in_path))
    if not capture.isOpened():raise RuntimeError(f'Cannot open video: {in_path}')
    fps=capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 1.0:fps=20.0
    cv2.setNumThreads(args.threads)
    own_detector=detector is None
    if own_detector:detector=BlazeFaceFullRange(args.confidence)
    guard=TemporalPrivacyGuard(max_missed=args.max_missed,
                               min_iou=args.min_iou,max_center_distance=args.max_center_distance)
    target=args.output/'temporal_protected.mp4'
    writer=cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*'mp4v'),fps,(args.width,args.height))
    if not writer.isOpened():
        capture.release()
        if own_detector:detector.close()
        raise RuntimeError(f'Unable to initialize MP4 VideoWriter: {target}')
    comp_writer=None
    if args.compare:
        comp_path=args.output/'comparison_LOCAL_DEBUG_DO_NOT_STREAM.mp4'
        comp_writer=cv2.VideoWriter(str(comp_path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(args.width*2,args.height))
        if not comp_writer.isOpened():
            writer.release();capture.release()
            if own_detector:detector.close()
            raise RuntimeError('Could not open comparison VideoWriter')
        print('WARNING: The left panel of the comparison video can contain UNMASKED BYSTANDER FACES.')
    process=None
    try:
        import psutil
        process=psutil.Process();process.cpu_percent(None)
    except ImportError:pass
    log=args.output/'temporal_timeline.csv'
    fields=['frame','forced_detection_gap','blazeface_detections','active_masks','observed_masks',
            'persisted_masks','created_track_ids','expired_track_ids','active_track_ids',
            'persisted_track_ids','decode_resize_ms','detect_ms','track_ms','render_ms',
            'encode_ms','wall_frame_ms','cpu_percent_process','ram_mb_process']
    save_at=set()
    if args.drop_start is not None:
        save_at=set(range(max(0,args.drop_start-1),args.drop_start+args.drop_length+2))
    frames_done=0
    start_all=time.perf_counter()
    window_name='QuietFrame Step 1 - PROTECTED OUTPUT'
    try:
        with log.open('w',newline='',encoding='utf-8') as f:
            cw=csv.DictWriter(f,fieldnames=fields);cw.writeheader()
            for i in range(args.frames):
                t0=time.perf_counter()
                ok,original=capture.read()
                if not ok:break
                frame=resize_cover(original,args.width,args.height)
                t1=time.perf_counter()
                forced=(args.drop_start is not None and args.drop_start <= i < args.drop_start+args.drop_length)
                faces=[] if forced else detector.detect(frame)
                t2=time.perf_counter()
                tracks=guard.update(faces,frame.shape)
                t3=time.perf_counter()
                protected,regions=protect(frame,tracks,args.padding)
                t4=time.perf_counter()
                # No debug overlays written onto protected output: preserve comparable content.
                writer.write(protected)
                if comp_writer is not None:
                    baseline,_=protect(frame,faces,args.padding)
                    debug_header(baseline,'BASELINE: NO PERSISTENCE (LOCAL ONLY)',i,len(faces),len(faces),0,forced)
                    right=protected.copy()
                    held=sum(int(t.predicted) for t in tracks)
                    debug_header(right,'TEMPORAL GUARD: MAX 3 MISSES',i,len(faces),len(tracks),held,forced)
                    comp_writer.write(np.hstack([baseline,right]))
                t5=time.perf_counter()
                if i in save_at:
                    snap=protected.copy()
                    debug_header(snap,'TEMPORAL GUARD (DIAGNOSTIC)',i,len(faces),len(tracks),sum(t.predicted for t in tracks),forced)
                    cv2.imwrite(str(args.output/f'frame_{i:04d}_guard.png'),snap)
                if args.show:
                    preview=protected.copy()
                    debug_header(preview,'PROTECTED | Q quit',i,len(faces),len(tracks),sum(t.predicted for t in tracks),forced)
                    cv2.imshow(window_name,preview)
                    if cv2.waitKey(1)&0xFF in (ord('q'),27):
                        frames_done=i+1
                        break
                row={
                    'frame':i,'forced_detection_gap':int(forced),'blazeface_detections':len(faces),
                    'active_masks':len(regions),
                    'observed_masks':sum(not t.predicted for t in tracks),
                    'persisted_masks':sum(t.predicted for t in tracks),
                    'created_track_ids':';'.join(map(str,guard.last_created)),
                    'expired_track_ids':';'.join(map(str,guard.last_expired)),
                    'active_track_ids':';'.join(str(t.track_id) for t in tracks),
                    'persisted_track_ids':';'.join(str(t.track_id) for t in tracks if t.predicted),
                    'decode_resize_ms':round((t1-t0)*1000,3),
                    'detect_ms':round((t2-t1)*1000,3),'track_ms':round((t3-t2)*1000,3),
                    'render_ms':round((t4-t3)*1000,3),'encode_ms':round((t5-t4)*1000,3),
                    'wall_frame_ms':round((t5-t0)*1000,3),
                    'cpu_percent_process':process.cpu_percent(None) if process else '',
                    'ram_mb_process':round(process.memory_info().rss/1048576,2) if process else ''}
                cw.writerow(row)
                if i % 30 == 0:f.flush()
                frames_done=i+1
                if forced or (args.drop_start is not None and i==args.drop_start+args.drop_length):
                    print(f'frame {i}: forced_miss={forced} | current_detections={len(faces)} | '+
                          f'held_masks={row["persisted_masks"]} | expired={row["expired_track_ids"] or "-"}')
    finally:
        writer.release()
        if comp_writer is not None:comp_writer.release()
        capture.release()
        if own_detector:detector.close()
        if args.show:cv2.destroyAllWindows()
    elapsed=time.perf_counter()-start_all
    info={
        'experiment':'QuietFrame Step 1: temporal mask persistence demonstration',
        'timestamp':datetime.now().isoformat(),
        'background':str(in_path.resolve()),
        'detector':'MediaPipe BlazeFace full-range',
        'model_selection':1,
        'confidence_threshold':args.confidence,
        'max_missed':args.max_missed,
        'mask_padding':args.padding,
        'match_min_iou':args.min_iou,
        'match_max_center_distance':args.max_center_distance,
        'frames_processed':frames_done,
        'output_fps_source':fps,
        'total_wall_seconds':elapsed,
        'wall_fps_including_output_and_snapshots':frames_done/max(elapsed,1e-6),
        'width':args.width,'height':args.height,'threads':args.threads,
        'forced_drop_start':args.drop_start,'forced_drop_length':args.drop_length,
        'injected_missed_detections':args.drop_start is not None and args.drop_length>0,
        'warning':'Injected gaps test hold logic ONLY; NOT measured privacy recall or model robustness. Bounding box tracking is not identity re-identification.',
        'system':platform.platform(), 'opencv':cv2.__version__}
    (args.output/'metadata.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(f'Processed {frames_done} frames. Saved: {target}')
    print(f'Timeline: {log}')
    print(f'Metadata: {args.output/"metadata.json"}')
    return target


def main():
    p=argparse.ArgumentParser(description='QuietFrame Step 1 BlazeFace full-range and 3-frame temporal guard')
    p.add_argument('--background',required=True,help='Existing crowd.mp4 input (no foreground speaker needed in Step 1)')
    p.add_argument('--output',type=Path,default=Path('results/temporal_step1'))
    p.add_argument('--frames',type=int,default=120)
    p.add_argument('--width',type=int,default=640)
    p.add_argument('--height',type=int,default=360)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--confidence',type=float,default=.50,help='BlazeFace min_detection_confidence')
    p.add_argument('--max-missed',type=int,default=3)
    p.add_argument('--padding',type=float,default=.25)
    p.add_argument('--min-iou',type=float,default=.10)
    p.add_argument('--max-center-distance',type=float,default=.85)
    p.add_argument('--drop-start',type=int,default=None,help='First frame of artificial detection blackout')
    p.add_argument('--drop-length',type=int,default=0,help='Number of frames to suppress detector outputs')
    p.add_argument('--compare',action='store_true',help='Write local DEBUG two-panel baseline vs guard video (contains uncovered bystanders)')
    p.add_argument('--show',action='store_true',help='Display protected video during processing; Q to exit')
    args=p.parse_args()
    if args.frames<1 or args.width<64 or args.height<64 or args.threads<1 or args.max_missed<0 or not 0<=args.confidence<=1 or not 0<=args.padding<=1:
        p.error('Check frames/resolution/threads/max-missed/confidence/padding values')
    if args.drop_start is not None and (args.drop_start<1 or args.drop_length<1):
        p.error('--drop-start must be >=1 and requires --drop-length >=1')
    if args.drop_start is None and args.drop_length:
        p.error('--drop-length requires --drop-start')
    process_video(args)


if __name__=='__main__':main()
