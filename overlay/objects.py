"""Draw YOLO-detected object boxes and labels, one distinct color per class."""

from __future__ import annotations

import hashlib

import cv2

import config
from core.models import FrameState

_LABEL_COLOR_CACHE: dict[str, tuple[int, int, int]] = {}


def _color_for_label(label: str) -> tuple[int, int, int]:
    """Deterministic, distinct-ish BGR color per class label, cached."""
    if label not in _LABEL_COLOR_CACHE:
        digest = hashlib.md5(label.encode("utf-8")).digest()
        # Keep each channel in [60, 255] so no class renders too dark to read.
        _LABEL_COLOR_CACHE[label] = tuple(60 + b % 196 for b in digest[:3])
    return _LABEL_COLOR_CACHE[label]


def draw_objects(frame, frame_state: FrameState) -> None:
    """Draw every detected object's box + label onto frame (BGR, in place)."""
    for obj in frame_state.objects:
        color = _color_for_label(obj.label)
        x1, y1, x2, y2 = obj.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, config.OBJECT_BOX_THICKNESS)
        text = f"{obj.label} {obj.confidence:.2f}"
        cv2.putText(
            frame, text, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
            config.OBJECT_LABEL_FONT_SCALE, color, 1, cv2.LINE_AA,
        )
