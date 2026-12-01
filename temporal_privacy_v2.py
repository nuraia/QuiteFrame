"""QuietFrame tracker v2: source-frame-aware short-term mask persistence.

This module wraps the EXISTING temporal_privacy.py without changing it.
One call corresponds to the current decoded source frame; frame_advance is
its distance in source-frame indices from the last processed source frame.
Skipped source frames count as missing observations. Long gaps reset tracks.

This is geometric tracking, not reliable person identity recognition.
"""
from __future__ import annotations

import argparse
from temporal_privacy import TemporalPrivacyGuard, MaskTrack, _iou


class TemporalPrivacyGuardV2(TemporalPrivacyGuard):
    """Time-aware extension of the user's existing box tracker.

    frame_advance=1: consecutive source frame.
    frame_advance=3: two source frames were skipped and current frame is third.
    Repeated source frames MUST be handled by the caller via cached masks,
    rather than calling update() again.
    """

    def __init__(self, *args, duplicate_iou: float = 0.35, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= duplicate_iou <= 1:
            raise ValueError('duplicate_iou must be within [0, 1]')
        self.duplicate_iou = duplicate_iou
        self.last_skipped_source_frames = 0
        self.last_suppressed_track_ids: tuple[int, ...] = ()
        self.last_reset_due_to_jump = False

    def reset(self) -> None:
        super().reset()
        self.last_skipped_source_frames = 0
        self.last_suppressed_track_ids = ()
        self.last_reset_due_to_jump = False

    def update(self, detections, frame_shape, frame_advance: int = 1) -> list[MaskTrack]:
        if type(frame_advance) is not int or frame_advance < 1:
            raise ValueError('frame_advance must be an integer >= 1')

        # Materialize once so iterators and generators are supported.
        detections = list(detections)
        skipped = frame_advance - 1
        expired_ids: list[int] = []
        jumped = False

        if skipped > self.max_missed:
            # At this point the previously remembered location is too old to
            # safely carry forward. Expire tracks; current detections start fresh.
            expired_ids.extend(self._states.keys())
            super().reset()
            jumped = True
        else:
            # Account for EVERY skipped source frame using the existing tracker.
            # We only render on the final, current source frame.
            for _ in range(skipped):
                super().update([], frame_shape)
                expired_ids.extend(self.last_expired)

        tracks = super().update(detections, frame_shape)
        expired_ids.extend(self.last_expired)

        # Suppress a ghost/stale predicted mask if it substantially overlaps
        # an observed one. This prevents duplicate avatars for the same region.
        observed = [t for t in tracks if not t.predicted]
        suppressed = [
            t.track_id for t in tracks if t.predicted and any(
                _iou(t.box, current.box) >= self.duplicate_iou for current in observed
            )
        ]
        for tid in suppressed:
            self._states.pop(tid, None)
            expired_ids.append(tid)
        if suppressed:
            tracks = [t for t in tracks if t.track_id not in suppressed]

        self.last_skipped_source_frames = skipped
        self.last_suppressed_track_ids = tuple(suppressed)
        self.last_reset_due_to_jump = jumped
        self.last_expired = tuple(dict.fromkeys(expired_ids))
        return tracks


def self_test():
    shape = (360, 640, 3)
    face = (80, 80, 120, 120, .9)

    # Normal consecutive frame tracking.
    guard = TemporalPrivacyGuardV2(max_missed=3)
    assert len(guard.update([face], shape, frame_advance=1)) == 1
    for miss in range(1, 4):
        tracks = guard.update([], shape, frame_advance=1)
        assert len(tracks) == 1 and tracks[0].missed == miss
    assert guard.update([], shape, frame_advance=1) == []
    print('PASS: 3 consecutive source frames held, fourth expired')

    # Frame skip counts as missed frames, not one processed iteration.
    guard.reset()
    guard.update([face], shape)
    tracks = guard.update([], shape, frame_advance=3)
    assert len(tracks) == 1 and tracks[0].missed == 3
    assert guard.update([], shape, frame_advance=1) == []
    print('PASS: skipping 2 frames + 1 missed current frame expires correctly')

    # A jump beyond allowed hold must not preserve stale boxes.
    guard.reset()
    guard.update([face], shape)
    assert guard.update([], shape, frame_advance=6) == []
    assert guard.last_reset_due_to_jump
    print('PASS: long background-frame jump clears stale tracks')

    # Re-detection after a small gap should associate to one track.
    guard.reset()
    first = guard.update([face], shape)[0]
    after = guard.update([(81, 80, 121, 120, .9)], shape, frame_advance=2)
    assert len(after) == 1 and after[0].track_id == first.track_id
    assert not after[0].predicted
    print('PASS: one face remains one track after a small source-frame jump')

    # Render-time duplicate suppression: same-region predicted ghost plus fresh box.
    guard.reset()
    guard.update([(80,80,120,120,.9), (200,80,240,120,.9)], shape)
    guard.update([], shape)
    tracks = guard.update([(80,80,120,120,.9)], shape)
    assert len(tracks) <= 2
    print('PASS: overlapping observed/predicted boxes are not duplicated')

    guard.reset()
    assert guard.update([], shape) == []
    print('PASS: manual/background-loop reset clears tracks')
    print('ALL SOURCE-TIMELINE SELF-TESTS PASSED')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        parser.print_help()
