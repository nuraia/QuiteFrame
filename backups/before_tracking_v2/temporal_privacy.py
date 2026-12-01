"""QuietFrame Step 1: CPU-friendly, detector-agnostic temporal face-mask persistence.

This module does not change the original app.py, privacy.py or detector.py.
Input: detector boxes (x1,y1,x2,y2[,score]), x2/y2 exclusive, one frame at a time.
Output: MaskTrack objects for observed and short-term predicted boxes.

Policy: max_missed=3 -> mask on missed frames #1, #2, #3, removed on #4.
This is short-horizon bounding-box continuity, NOT facial recognition or
anonymity guaranteed for faces that were never detected or drift out of a box.

Run: python temporal_privacy.py --self-test
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Iterable


Box = tuple[float, float, float, float]


def _iou(a: Box, b: Box) -> float:
    l, t = max(a[0], b[0]), max(a[1], b[1])
    r, bot = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, r-l) * max(0.0, bot-t)
    if intersection <= 0:
        return 0.0
    area_a = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    area_b = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    return intersection / max(1e-6, area_a + area_b - intersection)


def _center(box: Box) -> tuple[float,float]:
    return ((box[0]+box[2])/2.0, (box[1]+box[3])/2.0)


def _shift(box: Box, dx: float, dy: float) -> Box:
    return box[0]+dx, box[1]+dy, box[2]+dx, box[3]+dy


def _clip(box: Box, width: int, height: int) -> Box | None:
    l, t, r, b = box
    clipped = max(0.0, l), max(0.0, t), min(float(width), r), min(float(height), b)
    if clipped[2] - clipped[0] < 2 or clipped[3] - clipped[1] < 2:
        return None
    return clipped


@dataclass(frozen=True)
class MaskTrack:
    """A mask to render for the current frame, never a real-world identity."""
    track_id: int
    box: Box
    missed: int
    predicted: bool
    score: float | None


@dataclass
class _State:
    track_id: int
    box: Box
    last_observed: Box
    velocity: tuple[float,float]
    missed: int = 0
    score: float | None = None


class TemporalPrivacyGuard:
    def __init__(self, max_missed: int = 3, min_iou: float = 0.10,
                 max_center_distance: float = 0.85, velocity_smoothing: float = 0.5):
        """Keep masks briefly when a known face disappears from detector output.

        max_center_distance: displacement in units of the larger face dimension.
        min_iou: overlap match threshold (distance match is fallback).
        velocity_smoothing: exponential averaging of per-frame movement.
        """
        if max_missed < 0:
            raise ValueError('max_missed must be >= 0')
        if not 0 <= min_iou <= 1:
            raise ValueError('min_iou must be in [0,1]')
        if max_center_distance < 0:
            raise ValueError('max_center_distance must be >= 0')
        if not 0 <= velocity_smoothing <= 1:
            raise ValueError('velocity_smoothing must be in [0,1]')
        self.max_missed = int(max_missed)
        self.min_iou = float(min_iou)
        self.max_center_distance = float(max_center_distance)
        self.velocity_smoothing = float(velocity_smoothing)
        self._next_id = 1
        self._states: dict[int, _State] = {}
        self.last_created: tuple[int,...] = ()
        self.last_expired: tuple[int,...] = ()

    def reset(self) -> None:
        self._states.clear()
        self._next_id = 1
        self.last_created = ()
        self.last_expired = ()

    def update(self, detections: Iterable[tuple], frame_shape: tuple[int,...]) -> list[MaskTrack]:
        """Consume one (sequential) video frame of detected face boxes.

        frame_shape: np.ndarray.shape e.g. (360,640,3). No OpenCV dependency.
        """
        if len(frame_shape) < 2:
            raise ValueError('Invalid frame shape')
        height, width = int(frame_shape[0]), int(frame_shape[1])
        if width <= 0 or height <= 0:
            raise ValueError('Frame dimensions must be positive')

        clean: list[tuple[Box, float | None]] = []
        for det in detections:
            if len(det) < 4:
                raise ValueError('Detection requires x1,y1,x2,y2')
            box = _clip(tuple(float(n) for n in det[:4]), width, height)
            if box is not None:
                clean.append((box, float(det[4]) if len(det) > 4 and det[4] is not None else None))

        # Associate each detection to at most one existing track.
        # Predict one step forward using smoothed bounding-box center velocity.
        candidates: list[tuple[float, int, int]] = []
        for tid, track in self._states.items():
            pred = _clip(_shift(track.box, *track.velocity), width, height)
            if pred is None:
                continue
            pcx, pcy = _center(pred)
            prev_side = max(pred[2]-pred[0], pred[3]-pred[1], 1.0)
            for j, (det, _) in enumerate(clean):
                dcx, dcy = _center(det)
                overlap = _iou(pred, det)
                distance = hypot(dcx-pcx, dcy-pcy) / prev_side
                prev_area = (pred[2]-pred[0])*(pred[3]-pred[1])
                det_area = (det[2]-det[0])*(det[3]-det[1])
                size_ratio = det_area/max(1e-6,prev_area)
                if not (0.35 <= size_ratio <= 2.9):
                    continue
                if overlap >= self.min_iou or distance <= self.max_center_distance:
                    # Prioritize overlap; distance breaks ties/handles brief jumps.
                    rank = overlap*2.0 - distance*0.25
                    candidates.append((rank, tid, j))

        candidates.sort(reverse=True)
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        pairs: list[tuple[int,int]] = []
        for _rank, tid, j in candidates:
            if tid not in matched_tracks and j not in matched_detections:
                matched_tracks.add(tid)
                matched_detections.add(j)
                pairs.append((tid,j))

        for tid,j in pairs:
            state = self._states[tid]
            box, score = clean[j]
            oldx, oldy = _center(state.last_observed)
            newx, newy = _center(box)
            elapsed = state.missed + 1
            measured_v = ((newx-oldx)/elapsed, (newy-oldy)/elapsed)
            s = self.velocity_smoothing
            vx = (1.0-s)*state.velocity[0] + s*measured_v[0]
            vy = (1.0-s)*state.velocity[1] + s*measured_v[1]
            state.box = box
            state.last_observed = box
            state.velocity = (vx, vy)
            state.missed = 0
            state.score = score

        expired: list[int] = []
        for tid,state in list(self._states.items()):
            if tid in matched_tracks:
                continue
            state.missed += 1
            if state.missed > self.max_missed:
                expired.append(tid)
                del self._states[tid]
                continue
            predicted = _clip(_shift(state.box, *state.velocity), width, height)
            if predicted is None:
                expired.append(tid)
                del self._states[tid]
            else:
                state.box = predicted

        created: list[int] = []
        for j, (box, score) in enumerate(clean):
            if j in matched_detections:
                continue
            tid = self._next_id
            self._next_id += 1
            self._states[tid] = _State(
                track_id=tid, box=box, last_observed=box,
                velocity=(0.0,0.0), score=score
            )
            created.append(tid)

        self.last_created = tuple(created)
        self.last_expired = tuple(expired)
        return [MaskTrack(s.track_id, s.box, s.missed, s.missed > 0, s.score)
                for s in sorted(self._states.values(), key=lambda t:t.track_id)]


def run_self_test() -> None:
    shape = (360,640,3)
    guard = TemporalPrivacyGuard(max_missed=3)
    detected = guard.update([(60,70,110,120,.95)],shape)
    assert len(detected)==1 and detected[0].missed==0
    identity = detected[0].track_id
    detected = guard.update([(62,70,112,120,.95)],shape)
    assert len(detected)==1 and detected[0].track_id == identity
    for expected_missed in (1,2,3):
        tracked=guard.update([],shape)
        assert len(tracked)==1, f'Mask vanished at missed frame {expected_missed}'
        assert tracked[0].track_id == identity
        assert tracked[0].missed == expected_missed and tracked[0].predicted
        print(f'Missed frame {expected_missed}: mask PRESENT (track {identity})')
    tracked=guard.update([],shape)
    assert not tracked and identity in guard.last_expired
    print('Missed frame 4: mask EXPIRED (expected)')
    assert guard.update([(65,70,115,120,.95)],shape)[0].track_id != identity
    print('SELF-TEST PASSED: 3 missed frames retained; 4th expires; re-entry is a new track.')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='TemporalPrivacyGuard standalone deterministic test')
    p.add_argument('--self-test',action='store_true',help='Exercise 3-missed-frame persistence without dependencies')
    args = p.parse_args()
    run_self_test()
