"""Draw the hand/arm skeleton: colored per-finger bones, joints, and angle labels."""

from __future__ import annotations

import cv2
import numpy as np

import config
from core.models import ArmState, FingerState, FrameState, HandLandmark, HandState, Point3D

# Each finger's bone chain rooted at the wrist, in the same point order as
# FingerState.landmarks (base->tip) with WRIST prepended - mirrors the chain
# geometry.build_finger_state uses for curl, so the drawn skeleton matches
# what the angles were actually computed from.
_FINGER_CHAINS: dict[str, tuple[HandLandmark, ...]] = {
    "thumb": (HandLandmark.WRIST, HandLandmark.THUMB_CMC, HandLandmark.THUMB_MCP, HandLandmark.THUMB_IP, HandLandmark.THUMB_TIP),
    "index": (HandLandmark.WRIST, HandLandmark.INDEX_MCP, HandLandmark.INDEX_PIP, HandLandmark.INDEX_DIP, HandLandmark.INDEX_TIP),
    "middle": (HandLandmark.WRIST, HandLandmark.MIDDLE_MCP, HandLandmark.MIDDLE_PIP, HandLandmark.MIDDLE_DIP, HandLandmark.MIDDLE_TIP),
    "ring": (HandLandmark.WRIST, HandLandmark.RING_MCP, HandLandmark.RING_PIP, HandLandmark.RING_DIP, HandLandmark.RING_TIP),
    "pinky": (HandLandmark.WRIST, HandLandmark.PINKY_MCP, HandLandmark.PINKY_PIP, HandLandmark.PINKY_DIP, HandLandmark.PINKY_TIP),
}

# The knuckle "web" across the palm, drawn in a neutral color.
_PALM_CONNECTIONS: tuple[tuple[HandLandmark, HandLandmark], ...] = (
    (HandLandmark.INDEX_MCP, HandLandmark.MIDDLE_MCP),
    (HandLandmark.MIDDLE_MCP, HandLandmark.RING_MCP),
    (HandLandmark.RING_MCP, HandLandmark.PINKY_MCP),
)


def _joint_radius(z: float) -> int:
    """Map MediaPipe relative depth z to a circle radius: nearer draws bigger."""
    span = config.SKELETON_Z_FAR - config.SKELETON_Z_NEAR
    t = (z - config.SKELETON_Z_NEAR) / span  # 0 at nearest, 1 at farthest
    t = float(np.clip(t, 0.0, 1.0))
    radius = config.SKELETON_JOINT_RADIUS_MAX - t * (config.SKELETON_JOINT_RADIUS_MAX - config.SKELETON_JOINT_RADIUS_MIN)
    return int(round(radius))


def _draw_point(frame, point: Point3D, color: tuple[int, int, int]) -> None:
    cv2.circle(frame, (point.px, point.py), _joint_radius(point.z), color, -1, cv2.LINE_AA)


def _draw_labels(frame, hand: HandState) -> None:
    for lm, point in hand.landmarks.items():
        cv2.putText(
            frame, lm.name, (point.px + 4, point.py - 4), cv2.FONT_HERSHEY_SIMPLEX,
            config.SKELETON_LABEL_FONT_SCALE, config.SKELETON_LABEL_COLOR, 1, cv2.LINE_AA,
        )


def _draw_finger_angles(frame, finger: FingerState) -> None:
    """Annotate each real joint with its live angle. Thumb has no DIP, so its
    landmarks are [CMC, MCP, IP, TIP] and mcp_angle/pip_angle sit one index
    later than the other fingers - see geometry.build_finger_state."""
    p0, p1, p2, p3 = finger.landmarks
    if finger.name == "thumb":
        joints = ((p1, finger.mcp_angle), (p2, finger.pip_angle))
    else:
        joints = ((p0, finger.mcp_angle), (p1, finger.pip_angle), (p2, finger.dip_angle))
    for point, angle in joints:
        cv2.putText(
            frame, f"{angle:.0f}", (point.px - 10, point.py + 14), cv2.FONT_HERSHEY_SIMPLEX,
            config.SKELETON_ANGLE_FONT_SCALE, config.SKELETON_ANGLE_COLOR, 1, cv2.LINE_AA,
        )


def _draw_hand(frame, hand: HandState, show_labels: bool, show_angles: bool) -> None:
    for src, dst in _PALM_CONNECTIONS:
        p1, p2 = hand.landmarks[src], hand.landmarks[dst]
        cv2.line(frame, (p1.px, p1.py), (p2.px, p2.py), config.SKELETON_PALM_COLOR, config.SKELETON_BONE_THICKNESS, cv2.LINE_AA)

    for name, chain in _FINGER_CHAINS.items():
        color = config.SKELETON_FINGER_COLORS[name]
        for a, b in zip(chain, chain[1:]):
            p1, p2 = hand.landmarks[a], hand.landmarks[b]
            cv2.line(frame, (p1.px, p1.py), (p2.px, p2.py), color, config.SKELETON_BONE_THICKNESS, cv2.LINE_AA)

    for point in hand.landmarks.values():
        _draw_point(frame, point, config.SKELETON_JOINT_COLOR)

    if show_labels:
        _draw_labels(frame, hand)
    if show_angles:
        for finger in hand.fingers.values():
            _draw_finger_angles(frame, finger)


def _draw_arm(frame, arm: ArmState, show_angles: bool) -> None:
    cv2.line(frame, (arm.shoulder.px, arm.shoulder.py), (arm.elbow.px, arm.elbow.py), config.SKELETON_ARM_COLOR, config.SKELETON_ARM_THICKNESS, cv2.LINE_AA)
    cv2.line(frame, (arm.elbow.px, arm.elbow.py), (arm.wrist.px, arm.wrist.py), config.SKELETON_ARM_COLOR, config.SKELETON_ARM_THICKNESS, cv2.LINE_AA)
    for point in (arm.shoulder, arm.elbow, arm.wrist):
        cv2.circle(frame, (point.px, point.py), config.SKELETON_ARM_JOINT_RADIUS, config.SKELETON_ARM_COLOR, -1, cv2.LINE_AA)

    if show_angles:
        cv2.putText(
            frame, f"{arm.elbow_angle:.0f}", (arm.elbow.px - 10, arm.elbow.py + 20), cv2.FONT_HERSHEY_SIMPLEX,
            config.SKELETON_ANGLE_FONT_SCALE, config.SKELETON_ANGLE_COLOR, 1, cv2.LINE_AA,
        )


def draw_skeleton(frame, frame_state: FrameState, show_labels: bool = False, show_angles: bool = False) -> None:
    """Draw every detected hand and arm skeleton onto frame (BGR, in place).

    show_labels prints each landmark's name next to its joint; show_angles
    prints each finger joint's and the elbow's live angle in degrees.
    """
    for hand in frame_state.hands:
        _draw_hand(frame, hand, show_labels, show_angles)
    for arm in frame_state.arms:
        _draw_arm(frame, arm, show_angles)
