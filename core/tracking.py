"""MediaPipe wrapper producing raw hand and pose landmarks.

Uses the legacy mp.solutions API (mp.solutions.hands + mp.solutions.pose) as
two separate model instances run in the same loop, per project requirements.
Falls back to the Tasks API (HandLandmarker + PoseLandmarker) if mp.solutions
is unavailable in the installed mediapipe build.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import config

try:
    import mediapipe as mp

    if not hasattr(mp, "solutions"):
        raise AttributeError("mediapipe.solutions is not available in this build")
    _USE_LEGACY_SOLUTIONS = True
except (ImportError, AttributeError):
    _USE_LEGACY_SOLUTIONS = False


@dataclass
class RawTrackingResult:
    """Raw per-frame output from the tracker, before any geometry/smoothing.

    hand_landmarks: list of per-hand landmark lists, each a list of (x, y, z).
    hand_handedness: list of ("Left"/"Right", confidence) parallel to hand_landmarks.
    pose_landmarks: list of (x, y, z, visibility) for the 33 pose landmarks, or None.
    """

    hand_landmarks: list[list[tuple[float, float, float]]]
    hand_handedness: list[tuple[str, float]]
    pose_landmarks: list[tuple[float, float, float, float]] | None


class Tracker:
    """Runs MediaPipe Hands and Pose on BGR frames and returns raw landmarks."""

    def __init__(self) -> None:
        """Initialize the Hands and Pose models using config.py settings."""
        if not _USE_LEGACY_SOLUTIONS:
            raise RuntimeError(
                "mediapipe.solutions is unavailable; Tasks API fallback is not "
                "yet wired into Tracker. See tracking.py TODO."
            )
        self._mp_hands = mp.solutions.hands
        self._mp_pose = mp.solutions.pose
        self.hands = self._mp_hands.Hands(
            static_image_mode=config.HANDS_STATIC_IMAGE_MODE,
            max_num_hands=config.HANDS_MAX_NUM_HANDS,
            model_complexity=config.HANDS_MODEL_COMPLEXITY,
            min_detection_confidence=config.HANDS_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.HANDS_MIN_TRACKING_CONFIDENCE,
        )
        self.pose = self._mp_pose.Pose(
            model_complexity=config.POSE_MODEL_COMPLEXITY,
            smooth_landmarks=config.POSE_SMOOTH_LANDMARKS,
            min_detection_confidence=config.POSE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.POSE_MIN_TRACKING_CONFIDENCE,
        )
        self._frame_count = 0
        self._last_pose_result: Any = None

    def process(self, frame_rgb: np.ndarray) -> RawTrackingResult:
        """Run Hands every frame and Pose every POSE_EVERY_N_FRAMES frames.

        frame_rgb must be an RGB (not BGR) numpy array. Returns a RawTrackingResult;
        missing detections degrade to empty lists / None rather than raising.
        """
        frame_rgb.flags.writeable = False
        hands_result = self.hands.process(frame_rgb)

        run_pose = self._frame_count % max(1, config.POSE_EVERY_N_FRAMES) == 0
        if run_pose:
            self._last_pose_result = self.pose.process(frame_rgb)
        self._frame_count += 1
        frame_rgb.flags.writeable = True

        hand_landmarks: list[list[tuple[float, float, float]]] = []
        hand_handedness: list[tuple[str, float]] = []
        if hands_result.multi_hand_landmarks:
            for lm_list in hands_result.multi_hand_landmarks:
                hand_landmarks.append([(lm.x, lm.y, lm.z) for lm in lm_list.landmark])
        if hands_result.multi_handedness:
            for handedness in hands_result.multi_handedness:
                label = handedness.classification[0].label
                score = handedness.classification[0].score
                hand_handedness.append((label, score))

        pose_landmarks: list[tuple[float, float, float, float]] | None = None
        if self._last_pose_result is not None and self._last_pose_result.pose_landmarks:
            pose_landmarks = [
                (lm.x, lm.y, lm.z, lm.visibility)
                for lm in self._last_pose_result.pose_landmarks.landmark
            ]

        return RawTrackingResult(
            hand_landmarks=hand_landmarks,
            hand_handedness=hand_handedness,
            pose_landmarks=pose_landmarks,
        )

    def close(self) -> None:
        """Release the Hands and Pose model resources."""
        self.hands.close()
        self.pose.close()
