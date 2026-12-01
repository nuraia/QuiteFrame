from pathlib import Path
from urllib.request import urlretrieve
import cv2

MODEL_URL = ('https://raw.githubusercontent.com/opencv/opencv_zoo/main/'
             'models/face_detection_yunet/face_detection_yunet_2023mar.onnx')
MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'face_detection_yunet_2023mar.onnx'


def ensure_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 10000:
        print('Downloading official OpenCV Zoo YuNet model...')
        temp = MODEL_PATH.with_suffix('.download')
        try:
            urlretrieve(MODEL_URL, temp)
            if temp.stat().st_size < 10000:
                raise RuntimeError('Downloaded model is unexpectedly small')
            temp.replace(MODEL_PATH)
        finally:
            temp.unlink(missing_ok=True)
    return str(MODEL_PATH)


class YuNetDetector:
    def __init__(self, width, height, score_threshold=0.65):
        self.model = cv2.FaceDetectorYN.create(
            ensure_model(), '', (width, height), score_threshold,
            0.3, 5000, cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
        )
        self.shape = (width, height)

    def detect(self, frame):
        h, w = frame.shape[:2]
        if self.shape != (w, h):
            self.model.setInputSize((w, h))
            self.shape = (w, h)
        _, faces = self.model.detect(frame)
        results = []
        if faces is None:
            return results
        for face in faces:
            x, y, bw, bh = [int(v) for v in face[:4]]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w, x + bw), min(h, y + bh)
            if x2 > x1 and y2 > y1:
                results.append((x1, y1, x2, y2, float(face[-1])))
        return results
