import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
import cv2
import psutil
from detector import YuNetDetector
from privacy import render


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--width',type=int,default=640)
    p.add_argument('--height',type=int,default=480)
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    cv2.setNumThreads(args.threads)
    detector=YuNetDetector(args.width,args.height)
    cap=cv2.VideoCapture(args.camera,cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,args.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,args.height)
    if not cap.isOpened(): raise RuntimeError('Cannot open webcam; close other camera applications or try --camera 1')
    selection_window='LOCAL PREVIEW - CLICK YOUR FACE (NEVER STREAM THIS WINDOW)'
    output_window='PROTECTED OUTPUT - R RESET - Q QUIT'
    cv2.namedWindow(selection_window,cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(output_window,cv2.WINDOW_AUTOSIZE)
    state={'pending':None,'selected':None,'misses':0}
    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN: state['pending']=(x,y)
    cv2.setMouseCallback(selection_window,click)
    logdir=Path(__file__).resolve().parent/'logs'; logdir.mkdir(exist_ok=True)
    logfile=logdir/f'session_{datetime.now():%Y%m%d_%H%M%S}.csv'
    process=psutil.Process(); process.cpu_percent(None)
    last=time.perf_counter(); fps=0.; n=0
    print('Click your face in LOCAL PREVIEW. Only PROTECTED OUTPUT may be streamed. R resets; Q quits.')
    try:
        with logfile.open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f)
            writer.writerow(['frame','timestamp','fps_smoothed','processing_ms','detect_ms','render_ms','faces','speaker_matched','process_cpu_percent','process_ram_mb'])
            while True:
                ok,frame=cap.read()
                if not ok: print('Camera read failed'); break
                t0=time.perf_counter(); faces=detector.detect(frame); t1=time.perf_counter()
                if state['pending'] is not None:
                    x,y=state['pending']; state['pending']=None
                    hits=[face for face in faces if face[0]<=x<=face[2] and face[1]<=y<=face[3]]
                    if hits: state['selected']=max(hits,key=lambda v:v[4]); state['misses']=0
                    else: print('No detected face at click. Try clicking inside a green box.')
                protected,speaker=render(frame,faces,state['selected'])
                if state['selected'] is not None:
                    if speaker is not None:
                        state['selected']=speaker; state['misses']=0
                    else:
                        state['misses']+=1
                        if state['misses']>=5: state['selected']=None
                preview=frame.copy()
                for face in faces:
                    x1,y1,x2,y2=face[:4]
                    cv2.rectangle(preview,(x1,y1),(x2,y2),(0,220,70),2)
                cv2.putText(preview,'LOCAL ONLY - click inside YOUR green face box',(8,25),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),3,cv2.LINE_AA)
                cv2.putText(preview,'LOCAL ONLY - click inside YOUR green face box',(8,25),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
                t2=time.perf_counter(); now=time.perf_counter(); inst=1/max(.00001,now-last);last=now
                fps=inst if n==0 else .85*fps+.15*inst
                cv2.putText(protected,f'PROTECTED | FPS {fps:.1f} | faces {len(faces)} | R reset | Q quit',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),2,cv2.LINE_AA)
                cv2.imshow(selection_window,preview);cv2.imshow(output_window,protected)
                writer.writerow([n,datetime.now().isoformat(),round(fps,2),round((t2-t0)*1000,2),round((t1-t0)*1000,2),round((t2-t1)*1000,2),len(faces),int(speaker is not None),process.cpu_percent(None),round(process.memory_info().rss/1048576,2)])
                if n%30==0:f.flush()
                n+=1
                key=cv2.waitKey(1)&0xff
                if key in (ord('q'),27):break
                if key==ord('r'):state['selected']=None;state['misses']=0
    finally:
        cap.release();cv2.destroyAllWindows();print('Saved benchmark:',logfile)

if __name__=='__main__':main()
