"""Pure math for angles, distances, normals, and orientation.

No drawing, no MediaPipe, no camera dependency - importable and unit-testable
on its own. Also hosts the HandState/ArmState builder functions, since the
main loop "builds state via geometry" from smoothed raw landmarks.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

import config
from core.models import (
    FINGER_LANDMARK_GROUPS,
    PALM_CENTER_LANDMARKS,
    ArmState,
    FingerState,
    HandLandmark,
    HandState,
    Point3D,
    PoseLandmark,
)

Vec3 = tuple[float, float, float]


def dot(v1: Sequence[float], v2: Sequence[float]) -> float:
    """Return the dot product of two vectors of equal length."""
    return float(np.dot(np.asarray(v1, dtype=float), np.asarray(v2, dtype=float)))


def cross(v1: Sequence[float], v2: Sequence[float]) -> Vec3:
    """Return the 3D cross product of two 3-vectors."""
    result = np.cross(np.asarray(v1, dtype=float), np.asarray(v2, dtype=float))
    return (float(result[0]), float(result[1]), float(result[2]))


def normalize(v: Sequence[float]) -> tuple[float, ...]:
    """Return the unit vector of v. Returns v unchanged (as floats) if v is near-zero."""
    arr = np.asarray(v, dtype=float)
    norm = np.linalg.norm(arr)
    if norm < 1e-9:
        return tuple(float(c) for c in arr)
    return tuple(float(c) for c in arr / norm)


def distance(p1: Sequence[float], p2: Sequence[float]) -> float:
    """Return the Euclidean distance between two points of equal dimensionality."""
    return float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float)))


def angle_between(v1: Sequence[float], v2: Sequence[float]) -> float:
    """Return the angle between two vectors, in degrees, in [0, 180]."""
    a1 = np.asarray(v1, dtype=float)
    a2 = np.asarray(v2, dtype=float)
    n1 = np.linalg.norm(a1)
    n2 = np.linalg.norm(a2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_theta = np.dot(a1, a2) / (n1 * n2)
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def joint_angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Return the angle at vertex b formed by points a-b-c, in degrees."""
    v1 = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    v2 = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    return angle_between(v1, v2)


def finger_curl(
    points: Sequence[Sequence[float]],
    max_angle_deg: float = config.MAX_FINGER_ANGLE_DEG,
    min_angle_deg: float = config.MIN_FINGER_ANGLE_DEG,
) -> float:
    """Map a chain of >=3 sequential joint points to a curl value in [0, 1].

    Uses the mean interior joint angle along the chain, so a 5-point chain
    (WRIST..TIP) works uniformly for every finger including the thumb - the
    caller passes thumb-specific max_angle_deg/min_angle_deg since the thumb's
    joints don't sweep as low as the other fingers' (see build_finger_state).
    """
    if len(points) < 3:
        raise ValueError("finger_curl needs at least 3 points to form a joint angle")
    angles = [joint_angle(points[i - 1], points[i], points[i + 1]) for i in range(1, len(points) - 1)]
    mean_angle = sum(angles) / len(angles)
    span = max_angle_deg - min_angle_deg
    curl = (max_angle_deg - mean_angle) / span
    return float(np.clip(curl, 0.0, 1.0))


def palm_normal(wrist: Sequence[float], index_mcp: Sequence[float], pinky_mcp: Sequence[float]) -> Vec3:
    """Return the unit normal of the palm plane defined by wrist, index_mcp, pinky_mcp."""
    v1 = np.asarray(index_mcp, dtype=float) - np.asarray(wrist, dtype=float)
    v2 = np.asarray(pinky_mcp, dtype=float) - np.asarray(wrist, dtype=float)
    return normalize(cross(v1, v2))


def hand_orientation(wrist: Sequence[float], middle_mcp: Sequence[float], normal: Sequence[float]) -> Vec3:
    """Return (roll, pitch, yaw) in degrees, approximated from the hand's local axes.

    forward = wrist->middle_mcp (the hand's long axis), up = palm_normal, and
    right = up x forward complete a local basis. Angles are extracted as a
    Tait-Bryan-style approximation (not a gimbal-safe full 3D decomposition) -
    good enough for HUD display and gesture heuristics, not for precise 3D pose.
    """
    forward = np.asarray(normalize(np.asarray(middle_mcp, dtype=float) - np.asarray(wrist, dtype=float)))
    up = np.asarray(normal, dtype=float)
    right = np.asarray(normalize(cross(up, forward)))
    true_up = np.asarray(normalize(cross(forward, right)))

    fx, fy, fz = forward
    yaw = np.degrees(np.arctan2(fx, fz))
    pitch = np.degrees(np.arctan2(-fy, np.sqrt(fx**2 + fz**2)))
    roll = np.degrees(np.arctan2(right[1], true_up[1]))
    return (float(roll), float(pitch), float(yaw))


def facing_from_normal(normal: Sequence[float], handedness: str) -> str:
    """Classify palm facing as 'toward_camera' / 'away' / 'edge_on' from the palm normal.

    MediaPipe's wrist/index_mcp/pinky_mcp winding order is mirrored between
    hands, so the raw cross-product z sign is flipped for the left hand to
    give a handedness-independent convention.
    """
    normal_z = normal[2]
    if handedness == "Left":
        normal_z = -normal_z
    if abs(normal_z) < config.FACING_EDGE_ON_THRESHOLD:
        return "edge_on"
    return "toward_camera" if normal_z > 0 else "away"


def bbox_from_points(
    points: Sequence[tuple[int, int]],
    padding: int = 0,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> tuple[int, int, int, int]:
    """Return a (x1, y1, x2, y2) pixel bounding box around points, padded and clamped."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1, x2 = min(xs) - padding, max(xs) + padding
    y1, y2 = min(ys) - padding, max(ys) + padding
    if frame_width is not None:
        x1, x2 = max(0, x1), min(frame_width, x2)
    if frame_height is not None:
        y1, y2 = max(0, y1), min(frame_height, y2)
    return (x1, y1, x2, y2)


def build_finger_state(name: str, wrist: Point3D, joint_points: list[Point3D]) -> FingerState:
    """Build a FingerState from a finger's 4 named landmarks (base->tip) plus the wrist.

    Thumb has no true PIP/DIP joints (its chain is CMC-MCP-IP-TIP), so its
    mcp_angle/pip_angle are computed at its real MCP/IP joints and dip_angle
    duplicates pip_angle to keep the schema uniform across all 5 fingers.
    """
    p0, p1, p2, p3 = joint_points
    # Every finger's curl chain is [wrist, *joints] - the thumb needs the wrist
    # reference too, since it closes mainly by rotating at the CMC joint (near
    # the wrist), not by bending at MCP/IP like the other fingers. Excluding
    # that CMC-adduction signal made a thumb tucked across the palm still read
    # as "extended" because MCP/IP alone barely change during that motion.
    chain = [wrist.xyz] + [p.xyz for p in joint_points]
    if name == "thumb":
        mcp_angle = joint_angle(p0.xyz, p1.xyz, p2.xyz)
        pip_angle = joint_angle(p1.xyz, p2.xyz, p3.xyz)
        dip_angle = pip_angle
        curl = finger_curl(chain, config.THUMB_MAX_ANGLE_DEG, config.THUMB_MIN_ANGLE_DEG)
        extended_threshold = config.THUMB_EXTENDED_CURL_THRESHOLD
    else:
        mcp_angle = joint_angle(wrist.xyz, p0.xyz, p1.xyz)
        pip_angle = joint_angle(p0.xyz, p1.xyz, p2.xyz)
        dip_angle = joint_angle(p1.xyz, p2.xyz, p3.xyz)
        curl = finger_curl(chain)
        extended_threshold = config.FINGER_EXTENDED_CURL_THRESHOLD

    tip_direction = normalize(np.asarray(p3.xyz) - np.asarray(p2.xyz))

    return FingerState(
        name=name,
        landmarks=joint_points,
        mcp_angle=mcp_angle,
        pip_angle=pip_angle,
        dip_angle=dip_angle,
        curl=curl,
        is_extended=curl < extended_threshold,
        tip_direction=tip_direction,
    )


def build_hand_state(
    handedness: str,
    confidence: float,
    raw_landmarks: list[tuple[float, float, float]],
    frame_width: int,
    frame_height: int,
) -> HandState:
    """Build a full HandState from 21 smoothed, normalized (x, y, z) landmark tuples."""
    landmarks: dict[HandLandmark, Point3D] = {
        HandLandmark(i): Point3D.from_normalized(x, y, z, frame_width, frame_height)
        for i, (x, y, z) in enumerate(raw_landmarks)
    }

    fingers: dict[str, FingerState] = {}
    for finger_name, lm_group in FINGER_LANDMARK_GROUPS.items():
        joint_points = [landmarks[lm] for lm in lm_group]
        fingers[finger_name] = build_finger_state(finger_name, landmarks[HandLandmark.WRIST], joint_points)

    palm_pts = np.array([landmarks[lm].xyz for lm in PALM_CENTER_LANDMARKS])
    palm_center_xyz = tuple(palm_pts.mean(axis=0))
    palm_center = Point3D.from_normalized(*palm_center_xyz, frame_width, frame_height)

    normal = palm_normal(
        landmarks[HandLandmark.WRIST].xyz,
        landmarks[HandLandmark.INDEX_MCP].xyz,
        landmarks[HandLandmark.PINKY_MCP].xyz,
    )
    roll, pitch, yaw = hand_orientation(
        landmarks[HandLandmark.WRIST].xyz, landmarks[HandLandmark.MIDDLE_MCP].xyz, normal
    )
    facing = facing_from_normal(normal, handedness)

    # The thumb's is_extended is decided by distance, not its angle-based curl:
    # closing the thumb happens mostly via CMC rotation, and the CMC-MCP-IP-TIP
    # chain's angles are numerically unstable when a segment points nearly
    # toward/away from the camera during hand rotation (MediaPipe's z is the
    # noisiest axis). How far the tip has swung from the palm is much more
    # robust to viewpoint than reconstructed joint angles.
    hand_size = distance(landmarks[HandLandmark.WRIST].xyz, landmarks[HandLandmark.MIDDLE_MCP].xyz)
    thumb_spread = distance(landmarks[HandLandmark.THUMB_TIP].xyz, landmarks[HandLandmark.INDEX_MCP].xyz)
    if hand_size > 1e-9:
        fingers["thumb"].is_extended = (thumb_spread / hand_size) > config.THUMB_SPREAD_EXTENDED_RATIO

    openness = float(np.mean([1.0 - f.curl for f in fingers.values()]))
    pinch_dist = distance(landmarks[HandLandmark.THUMB_TIP].xyz, landmarks[HandLandmark.INDEX_TIP].xyz)
    grip_aperture = distance(landmarks[HandLandmark.THUMB_TIP].xyz, landmarks[HandLandmark.MIDDLE_TIP].xyz)
    extended_fingers = [name for name, f in fingers.items() if f.is_extended]

    bbox = bbox_from_points(
        [(p.px, p.py) for p in landmarks.values()],
        padding=config.BBOX_PADDING_PX,
        frame_width=frame_width,
        frame_height=frame_height,
    )

    return HandState(
        handedness=handedness,
        confidence=confidence,
        landmarks=landmarks,
        fingers=fingers,
        palm_center=palm_center,
        palm_normal=normal,
        facing=facing,
        roll=roll,
        pitch=pitch,
        yaw=yaw,
        openness=openness,
        pinch_distance=pinch_dist,
        is_pinching=pinch_dist < config.PINCH_DISTANCE_THRESHOLD,
        grip_aperture=grip_aperture,
        extended_fingers=extended_fingers,
        finger_count=len(extended_fingers),
        bbox=bbox,
    )


def build_arm_state(
    side: str,
    raw_pose_landmarks: list[tuple[float, float, float, float]],
    frame_width: int,
    frame_height: int,
    min_visibility: float = 0.5,
) -> ArmState | None:
    """Build an ArmState for one side from the 33 raw Pose landmarks, or None if not visible enough.

    Only shoulder/elbow/wrist gate whether an arm is built at all - a typical
    desk webcam frames chest-up, so the hip is usually out of view. The hip is
    only needed for shoulder_abduction, which becomes None when it's missing
    rather than hiding the whole arm.
    """
    prefix = side.upper()
    shoulder_idx = PoseLandmark[f"{prefix}_SHOULDER"]
    elbow_idx = PoseLandmark[f"{prefix}_ELBOW"]
    wrist_idx = PoseLandmark[f"{prefix}_WRIST"]
    hip_idx = PoseLandmark[f"{prefix}_HIP"]

    needed = (shoulder_idx, elbow_idx, wrist_idx)
    if any(raw_pose_landmarks[idx][3] < min_visibility for idx in needed):
        return None

    def to_point(idx: PoseLandmark) -> Point3D:
        x, y, z, _visibility = raw_pose_landmarks[idx]
        return Point3D.from_normalized(x, y, z, frame_width, frame_height)

    shoulder, elbow, wrist = (to_point(idx) for idx in needed)

    elbow_angle = joint_angle(shoulder.xyz, elbow.xyz, wrist.xyz)
    upper_arm_vector = normalize(np.asarray(elbow.xyz) - np.asarray(shoulder.xyz))
    forearm_vector = normalize(np.asarray(wrist.xyz) - np.asarray(elbow.xyz))

    shoulder_abduction = None
    if raw_pose_landmarks[hip_idx][3] >= min_visibility:
        hip = to_point(hip_idx)
        torso_vertical = normalize(np.asarray(shoulder.xyz) - np.asarray(hip.xyz))
        shoulder_abduction = angle_between(upper_arm_vector, torso_vertical)

    return ArmState(
        side=side,
        shoulder=shoulder,
        elbow=elbow,
        wrist=wrist,
        elbow_angle=elbow_angle,
        shoulder_abduction=shoulder_abduction,
        forearm_vector=forearm_vector,
        upper_arm_vector=upper_arm_vector,
        is_raised=wrist.y < shoulder.y,
        extension=float(np.clip(elbow_angle / 180.0, 0.0, 1.0)),
    )
