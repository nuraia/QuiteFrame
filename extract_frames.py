import cv2

video = "assets/background/office.mp4"
frames = [0, 1, 20, 59, 79]

cap = cv2.VideoCapture(video)

for n in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ret, frame = cap.read()

    if ret:
        cv2.imwrite(f"diagnostic_{n}.png", frame)

cap.release()