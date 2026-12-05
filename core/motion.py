"""Temporal analysis over a rolling buffer of recent FrameStates.

Tracks per-hand velocity, dominant movement direction, wrist rotation rate,
and detects wave / reach / retract gestures. Stateful across frames (unlike
geometry.py/gestures.py) since it needs history - MotionTracker owns the
buffer, one instance lives for the life of the main loop.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

import config
from core.models import HandLandmark, HandState, MotionState

Vec3 = tuple[float, float, float]


class MotionTracker:
    """Keeps the last config.MOTION_BUFFER_SIZE FrameStates and derives MotionState."""

    def __init__(self, buffer_size: int = config.MOTION_BUFFER_SIZE) -> None:
        """Allocate the rolling frame buffer."""
        self._frames: deque = deque(maxlen=buffer_size)
        self._smoothed_velocity: dict[str, float] = {}

    def _hand_history(self, side: str) -> list[tuple[float, HandState]]:
        """Return (timestamp, HandState) pairs for side across the buffered frames, oldest first."""
        history = []
        for frame in self._frames:
            for hand in frame.hands:
                if hand.handedness == side:
                    history.append((frame.timestamp, hand))
                    break
        return history

    def _velocity(self, side: str, history: list[tuple[float, HandState]]) -> float:
        """Smoothed palm_center speed in px/sec."""
        if len(history) < 2:
            return self._smoothed_velocity.get(side, 0.0)
        (t0, h0), (t1, h1) = history[-2], history[-1]
        dt = t1 - t0
        if dt <= 0:
            return self._smoothed_velocity.get(side, 0.0)
        dist = math.hypot(h1.palm_center.px - h0.palm_center.px, h1.palm_center.py - h0.palm_center.py)
        raw = dist / dt
        prev = self._smoothed_velocity.get(side, raw)
        smoothed = config.MOTION_VELOCITY_ALPHA * raw + (1 - config.MOTION_VELOCITY_ALPHA) * prev
        self._smoothed_velocity[side] = smoothed
        return smoothed

    def _direction(self, history: list[tuple[float, HandState]]) -> str:
        """Dominant movement axis over the last MOTION_DIRECTION_WINDOW frames."""
        window = history[-config.MOTION_DIRECTION_WINDOW :]
        if len(window) < 2:
            return "static"
        (_t0, h0), (_t1, h1) = window[0], window[-1]
        dx = h1.palm_center.px - h0.palm_center.px
        dy = h1.palm_center.py - h0.palm_center.py
        if abs(dx) < config.MOTION_MOVEMENT_THRESHOLD_PX and abs(dy) < config.MOTION_MOVEMENT_THRESHOLD_PX:
            return "static"
        if abs(dx) >= abs(dy):
            return "right" if dx > 0 else "left"
        return "down" if dy > 0 else "up"  # image y increases downward

    def _rotation_rate(self, history: list[tuple[float, HandState]]) -> float:
        """Signed roll rate in deg/sec over the last MOTION_DIRECTION_WINDOW frames.

        Unwraps across the +/-180 boundary so a roll crossing it doesn't read
        as a huge spurious jump.
        """
        window = history[-config.MOTION_DIRECTION_WINDOW :]
        if len(window) < 2:
            return 0.0
        times = [t for t, _h in window]
        rolls_unwrapped = np.degrees(np.unwrap(np.radians([h.roll for _t, h in window])))
        dt_total = times[-1] - times[0]
        if dt_total <= 0:
            return 0.0
        return float((rolls_unwrapped[-1] - rolls_unwrapped[0]) / dt_total)

    @staticmethod
    def _rotation_direction(rate: float) -> str:
        """Classify a signed rotation rate. Positive rate -> counterclockwise (math convention)."""
        if rate > config.MOTION_ROTATION_THRESHOLD_DEG_PER_SEC:
            return "counterclockwise"
        if rate < -config.MOTION_ROTATION_THRESHOLD_DEG_PER_SEC:
            return "clockwise"
        return "none"

    def _is_waving(self, current_hand: HandState, history: list[tuple[float, HandState]]) -> bool:
        """>=MOTION_WAVE_MIN_REVERSALS x-axis direction reversals within the wave window, hand open."""
        if current_hand.openness < config.MOTION_WAVE_OPENNESS_THRESHOLD:
            return False
        if not history:
            return False
        now = history[-1][0]
        recent = [h for t, h in history if now - t <= config.MOTION_WAVE_WINDOW_SEC]
        if len(recent) < config.MOTION_WAVE_MIN_REVERSALS + 1:
            return False

        reversals = 0
        prev_sign = 0
        prev_x = recent[0].palm_center.px
        for hand in recent[1:]:
            dx = hand.palm_center.px - prev_x
            prev_x = hand.palm_center.px
            if abs(dx) < config.MOTION_WAVE_MIN_DELTA_PX:
                continue
            sign = 1 if dx > 0 else -1
            if prev_sign != 0 and sign != prev_sign:
                reversals += 1
            prev_sign = sign
        return reversals >= config.MOTION_WAVE_MIN_REVERSALS

    @staticmethod
    def _reach_label(history: list[tuple[float, HandState]]) -> str | None:
        """'reach' if the wrist has moved toward the camera over the window, 'retract' if away, else None."""
        window = history[-config.MOTION_DIRECTION_WINDOW :]
        if len(window) < 2:
            return None
        z0 = window[0][1].landmarks[HandLandmark.WRIST].z
        z1 = window[-1][1].landmarks[HandLandmark.WRIST].z
        dz = z1 - z0
        if dz < -config.MOTION_REACH_Z_THRESHOLD:
            return "reach"  # more negative z = closer to camera
        if dz > config.MOTION_REACH_Z_THRESHOLD:
            return "retract"
        return None

    def update(self, frame_state) -> MotionState:
        """Push frame_state into the buffer and return the derived MotionState.

        frame_state.hands must already be populated - this reads them, it
        doesn't build them.
        """
        self._frames.append(frame_state)

        hand_velocity: dict[str, float] = {}
        hand_direction: dict[str, str] = {}
        wrist_rotation_rate: dict[str, float] = {}
        rotation_direction: dict[str, str] = {}
        active_movements: list[str] = []

        for hand in frame_state.hands:
            side = hand.handedness
            history = self._hand_history(side)

            hand_velocity[side] = self._velocity(side, history)
            hand_direction[side] = self._direction(history)

            rate = self._rotation_rate(history)
            wrist_rotation_rate[side] = rate
            direction = self._rotation_direction(rate)
            rotation_direction[side] = direction
            if direction != "none":
                active_movements.append(f"{side}_rotate_{'ccw' if direction == 'counterclockwise' else 'cw'}")

            if self._is_waving(hand, history):
                active_movements.append(f"{side}_wave")

            reach_label = self._reach_label(history)
            if reach_label:
                active_movements.append(f"{side}_{reach_label}")

        return MotionState(
            hand_velocity=hand_velocity,
            hand_direction=hand_direction,
            wrist_rotation_rate=wrist_rotation_rate,
            rotation_direction=rotation_direction,
            active_movements=active_movements,
        )
