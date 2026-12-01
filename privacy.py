
import cv2


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    return inter / max(1, area_a + area_b - inter)


def cartoon_face(image, face):
    x1, y1, x2, y2 = map(int, face[:4])

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    rx = max(8, int((x2 - x1) * 0.65))
    ry = max(8, int((y2 - y1) * 0.67))

    # Muted slate-gray avatar
    fill = (165, 169, 172)
    outline = (105, 111, 119)
    features = (85, 91, 99)

    cv2.ellipse(
        image, (cx, cy), (rx, ry),
        0, 0, 360, fill, -1, cv2.LINE_AA
    )

    cv2.ellipse(
        image, (cx, cy), (rx, ry),
        0, 0, 360, outline, 2, cv2.LINE_AA
    )

    for dx in (-rx // 3, rx // 3):
        cv2.circle(
            image,
            (cx + dx, cy - ry // 8),
            max(2, rx // 12),
            features,
            -1,
            cv2.LINE_AA
        )

    cv2.ellipse(
        image,
        (cx, cy + ry // 4),
        (max(3, rx // 3), max(3, ry // 8)),
        0, 0, 180,
        features,
        2,
        cv2.LINE_AA
    )


def mask_all_faces(frame, faces):
    """
    Apply synthetic cartoon masks to every detected
    face in the prerecorded background video.
    """
    output = frame.copy()

    for face in faces:
        cartoon_face(output, face)

    return output


def render(frame, faces, selected_box):
    """
    Retained for compatibility with the previous
    recorded-video testing implementation.
    """
    output = frame.copy()
    speaker = None

    if selected_box is not None:
        ranked = sorted(
            ((iou(selected_box, face), face) for face in faces),
            key=lambda item: item[0],
            reverse=True
        )

        if ranked and ranked[0][0] >= 0.30:
            speaker = ranked[0][1]

    for face in faces:
        if speaker is not None and face is speaker:
            continue

        cartoon_face(output, face)

    return output, speaker
