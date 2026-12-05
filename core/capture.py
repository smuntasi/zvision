"""VideoCapture wrapper: resolution, mirroring, and FPS tracking."""

from __future__ import annotations

import time

import cv2
import numpy as np

import config


class Capture:
    """Wraps cv2.VideoCapture with requested resolution, mirroring, and FPS."""

    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        width: int = config.REQUESTED_WIDTH,
        height: int = config.REQUESTED_HEIGHT,
        mirror: bool = config.MIRROR_HORIZONTAL,
    ) -> None:
        """Open the camera at camera_index and request the given resolution."""
        self.mirror = mirror
        self._cap = cv2.VideoCapture(camera_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._last_time = time.perf_counter()
        self._fps = 0.0

    def is_opened(self) -> bool:
        """Return True if the underlying camera device opened successfully."""
        return self._cap.isOpened()

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read one frame, applying mirroring, and update the FPS estimate.

        Returns (success, frame_bgr). frame_bgr is None when success is False.
        """
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        if self.mirror:
            frame = cv2.flip(frame, 1)
        now = time.perf_counter()
        dt = now - self._last_time
        self._last_time = now
        if dt > 0:
            instant_fps = 1.0 / dt
            self._fps = self._fps * 0.9 + instant_fps * 0.1 if self._fps else instant_fps
        return True, frame

    @property
    def fps(self) -> float:
        """Return the current smoothed FPS estimate."""
        return self._fps

    @property
    def resolution(self) -> tuple[int, int]:
        """Return the actual (width, height) negotiated with the camera device."""
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    def release(self) -> None:
        """Release the underlying camera device."""
        self._cap.release()
