"""Normalized coordinate grid over the hand+arm region, plus an optional faint
full-frame grid. Gives a downstream VLM stable spatial anchors instead of raw
pixel/normalized coordinates.
"""

from __future__ import annotations

import cv2

import config
from core.geometry import bbox_from_points
from core.models import ArmState, FrameState, HandLandmark, HandState

_FINGERTIPS: tuple[HandLandmark, ...] = (
    HandLandmark.THUMB_TIP,
    HandLandmark.INDEX_TIP,
    HandLandmark.MIDDLE_TIP,
    HandLandmark.RING_TIP,
    HandLandmark.PINKY_TIP,
)


def _region_bbox(hand: HandState, arm: ArmState | None, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    points = [(p.px, p.py) for p in hand.landmarks.values()]
    if arm is not None:
        points += [(arm.shoulder.px, arm.shoulder.py), (arm.elbow.px, arm.elbow.py), (arm.wrist.px, arm.wrist.py)]
    return bbox_from_points(points, padding=config.GRID_REGION_PADDING_PX, frame_width=frame_w, frame_height=frame_h)


def _cell_of(px: int, py: int, bbox: tuple[int, int, int, int], n: int) -> tuple[int, int]:
    x1, y1, x2, y2 = bbox
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    col = min(n - 1, max(0, int((px - x1) / w * n)))
    row = min(n - 1, max(0, int((py - y1) / h * n)))
    return row, col


def _highlight_cell(frame, bbox: tuple[int, int, int, int], n: int, row: int, col: int, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = bbox
    cw, ch = (x2 - x1) / n, (y2 - y1) / n
    cx1, cx2 = int(x1 + col * cw), int(x1 + (col + 1) * cw)
    cy1, cy2 = int(y1 + row * ch), int(y1 + (row + 1) * ch)
    overlay = frame.copy()
    cv2.rectangle(overlay, (cx1, cy1), (cx2, cy2), color, -1)
    cv2.addWeighted(overlay, config.GRID_HIGHLIGHT_ALPHA, frame, 1 - config.GRID_HIGHLIGHT_ALPHA, 0, frame)


def _draw_grid_lines(frame, bbox: tuple[int, int, int, int], n: int, color: tuple[int, int, int], thickness: int) -> None:
    x1, y1, x2, y2 = bbox
    for i in range(n + 1):
        x = int(x1 + (x2 - x1) * i / n)
        cv2.line(frame, (x, y1), (x, y2), color, thickness, cv2.LINE_AA)
        y = int(y1 + (y2 - y1) * i / n)
        cv2.line(frame, (x1, y), (x2, y), color, thickness, cv2.LINE_AA)


def _draw_axis_labels(frame, bbox: tuple[int, int, int, int], n: int, frame_w: int, frame_h: int) -> None:
    """Label grid lines with their normalized (0.0-1.0) position in the FULL frame."""
    x1, y1, x2, y2 = bbox
    top_y = max(10, y1 - 4)
    for i in range(n + 1):
        x = int(x1 + (x2 - x1) * i / n)
        cv2.putText(
            frame, f"{x / frame_w:.2f}", (x - 14, top_y), cv2.FONT_HERSHEY_SIMPLEX,
            config.GRID_LABEL_FONT_SCALE, config.GRID_LABEL_COLOR, 1, cv2.LINE_AA,
        )
        y = int(y1 + (y2 - y1) * i / n)
        left_x = max(2, x1 - 38)
        cv2.putText(
            frame, f"{y / frame_h:.2f}", (left_x, y + 4), cv2.FONT_HERSHEY_SIMPLEX,
            config.GRID_LABEL_FONT_SCALE, config.GRID_LABEL_COLOR, 1, cv2.LINE_AA,
        )


def _draw_hand_grid(frame, hand: HandState, arm: ArmState | None, frame_w: int, frame_h: int) -> None:
    bbox = _region_bbox(hand, arm, frame_w, frame_h)
    _draw_grid_lines(frame, bbox, config.GRID_SIZE, config.GRID_LINE_COLOR, config.GRID_LINE_THICKNESS)
    _draw_axis_labels(frame, bbox, config.GRID_SIZE, frame_w, frame_h)

    for lm in _FINGERTIPS:
        point = hand.landmarks[lm]
        row, col = _cell_of(point.px, point.py, bbox, config.GRID_SIZE)
        _highlight_cell(frame, bbox, config.GRID_SIZE, row, col, config.GRID_HIGHLIGHT_FINGERTIP_COLOR)

    row, col = _cell_of(hand.palm_center.px, hand.palm_center.py, bbox, config.GRID_SIZE)
    _highlight_cell(frame, bbox, config.GRID_SIZE, row, col, config.GRID_HIGHLIGHT_PALM_COLOR)


def draw_fullframe_grid(frame) -> None:
    """Draw a faint N x N grid spanning the entire frame, for absolute reference."""
    h, w = frame.shape[:2]
    _draw_grid_lines(frame, (0, 0, w, h), config.GRID_FULLFRAME_SIZE, config.GRID_FULLFRAME_COLOR, config.GRID_FULLFRAME_THICKNESS)


def draw_grid(frame, frame_state: FrameState) -> None:
    """Draw the normalized grid over each detected hand's (+ matching arm's) region."""
    w, h = frame_state.resolution
    arms_by_side = {arm.side: arm for arm in frame_state.arms}
    for hand in frame_state.hands:
        arm = arms_by_side.get(hand.handedness)
        _draw_hand_grid(frame, hand, arm, w, h)
