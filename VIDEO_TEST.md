# Recorded video testing (research prototype)

Install dependencies using existing requirements.txt. Download the YuNet ONNX file to models/face_detection_yunet_2023mar.onnx as in the prior setup; this package does not bundle model weights.

Run from project directory:

    .\.venv\Scripts\python.exe app.py --video "E:\Videos\crowd.mp4" --loop

Click a face in LOCAL PREVIEW to designate the visible speaker. Other detected faces receive muted gray avatars. R resets, Q quits. At video loop boundary selection resets. Video runs as quickly as processing permits, not necessarily source playback speed. CSV logs are in logs/.

**Privacy warning:** Clear background mode leaves faces missed by the detector visible. Tracking uses bounding box IoU only and can switch identities during crossings. Never use this prototype for confidential calls or claim it guarantees anonymization. A photo/video test does not establish real-world privacy accuracy. Use licensed or consented videos.
