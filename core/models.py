"""Dataclasses for every structured object Z Vision produces per frame.

Every dataclass here exposes to_dict() returning a fully JSON-serializable
nested dict, since FrameState is ultimately fed to a downstream VLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class HandLandmark(IntEnum):
    """The 21 MediaPipe hand landmarks, named. Values match MediaPipe's native index order."""

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


class PoseLandmark(IntEnum):
    """The subset of MediaPipe Pose's 33 landmarks Z Vision uses for arm tracking.

    Values match MediaPipe's native Pose index order.
    """

    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24


# Each finger's 4 named landmarks, base->tip, excluding WRIST (which is shared context).
FINGER_LANDMARK_GROUPS: dict[str, tuple[HandLandmark, ...]] = {
    "thumb": (HandLandmark.THUMB_CMC, HandLandmark.THUMB_MCP, HandLandmark.THUMB_IP, HandLandmark.THUMB_TIP),
    "index": (HandLandmark.INDEX_MCP, HandLandmark.INDEX_PIP, HandLandmark.INDEX_DIP, HandLandmark.INDEX_TIP),
    "middle": (HandLandmark.MIDDLE_MCP, HandLandmark.MIDDLE_PIP, HandLandmark.MIDDLE_DIP, HandLandmark.MIDDLE_TIP),
    "ring": (HandLandmark.RING_MCP, HandLandmark.RING_PIP, HandLandmark.RING_DIP, HandLandmark.RING_TIP),
    "pinky": (HandLandmark.PINKY_MCP, HandLandmark.PINKY_PIP, HandLandmark.PINKY_DIP, HandLandmark.PINKY_TIP),
}

# Landmarks averaged to approximate the palm center.
PALM_CENTER_LANDMARKS: tuple[HandLandmark, ...] = (
    HandLandmark.WRIST,
    HandLandmark.INDEX_MCP,
    HandLandmark.MIDDLE_MCP,
    HandLandmark.RING_MCP,
    HandLandmark.PINKY_MCP,
)


@dataclass
class Point3D:
    """A single landmark position in both normalized and pixel space."""

    x: float  # normalized 0-1
    y: float  # normalized 0-1
    z: float  # relative depth, MediaPipe convention (smaller/negative = closer to camera)
    px: int  # pixel x
    py: int  # pixel y

    @classmethod
    def from_normalized(cls, x: float, y: float, z: float, width: int, height: int) -> "Point3D":
        """Build a Point3D from normalized coordinates plus the frame's pixel size."""
        return cls(x=x, y=y, z=z, px=int(round(x * width)), py=int(round(y * height)))

    @property
    def xyz(self) -> tuple[float, float, float]:
        """Return the normalized (x, y, z) tuple, for use with pure geometry functions."""
        return (self.x, self.y, self.z)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation."""
        return {"x": self.x, "y": self.y, "z": self.z, "px": self.px, "py": self.py}


@dataclass
class FingerState:
    """Per-finger geometry and derived metrics."""

    name: str  # "thumb".."pinky"
    landmarks: list[Point3D]  # 4 points, base->tip
    mcp_angle: float  # degrees
    pip_angle: float
    dip_angle: float
    curl: float  # 0.0 fully extended -> 1.0 fully curled
    is_extended: bool
    tip_direction: tuple[float, float, float]  # unit vector of the last segment

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation."""
        return {
            "name": self.name,
            "landmarks": [p.to_dict() for p in self.landmarks],
            "mcp_angle": self.mcp_angle,
            "pip_angle": self.pip_angle,
            "dip_angle": self.dip_angle,
            "curl": self.curl,
            "is_extended": self.is_extended,
            "tip_direction": list(self.tip_direction),
        }


@dataclass
class HandState:
    """Full per-hand state: raw landmarks, per-finger metrics, and derived hand metrics."""

    handedness: str  # "Left" / "Right"
    confidence: float
    landmarks: dict[HandLandmark, Point3D]
    fingers: dict[str, FingerState]
    palm_center: Point3D
    palm_normal: tuple[float, float, float]  # 3D unit normal from wrist/index_mcp/pinky_mcp
    facing: str  # "toward_camera" / "away" / "edge_on"
    roll: float  # degrees, rotation about forearm axis
    pitch: float
    yaw: float
    openness: float  # 0-1, mean of (1 - curl) across fingers
    pinch_distance: float  # normalized thumb_tip <-> index_tip
    is_pinching: bool
    grip_aperture: float  # thumb_tip <-> middle_tip, proxy for holding size
    extended_fingers: list[str]
    finger_count: int
    bbox: tuple[int, int, int, int]  # x1,y1,x2,y2 pixels
    gesture: str = "unknown"
    gesture_confidence: float = 0.0

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation."""
        return {
            "handedness": self.handedness,
            "confidence": self.confidence,
            "landmarks": {lm.name: p.to_dict() for lm, p in self.landmarks.items()},
            "fingers": {name: f.to_dict() for name, f in self.fingers.items()},
            "palm_center": self.palm_center.to_dict(),
            "palm_normal": list(self.palm_normal),
            "facing": self.facing,
            "roll": self.roll,
            "pitch": self.pitch,
            "yaw": self.yaw,
            "openness": self.openness,
            "pinch_distance": self.pinch_distance,
            "is_pinching": self.is_pinching,
            "grip_aperture": self.grip_aperture,
            "extended_fingers": self.extended_fingers,
            "finger_count": self.finger_count,
            "bbox": list(self.bbox),
            "gesture": self.gesture,
            "gesture_confidence": self.gesture_confidence,
        }


@dataclass
class ArmState:
    """Full per-arm state: shoulder/elbow/wrist geometry and derived metrics."""

    side: str  # "Left"/"Right"
    shoulder: Point3D
    elbow: Point3D
    wrist: Point3D
    elbow_angle: float  # shoulder-elbow-wrist, 180 = straight
    shoulder_abduction: float | None  # angle of upper arm vs torso vertical; None if hip isn't visible
    forearm_vector: tuple[float, float, float]
    upper_arm_vector: tuple[float, float, float]
    is_raised: bool  # wrist above shoulder in image space
    extension: float  # 0 fully bent -> 1 fully straight

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation."""
        return {
            "side": self.side,
            "shoulder": self.shoulder.to_dict(),
            "elbow": self.elbow.to_dict(),
            "wrist": self.wrist.to_dict(),
            "elbow_angle": self.elbow_angle,
            "shoulder_abduction": self.shoulder_abduction,
            "forearm_vector": list(self.forearm_vector),
            "upper_arm_vector": list(self.upper_arm_vector),
            "is_raised": self.is_raised,
            "extension": self.extension,
        }


@dataclass
class MotionState:
    """Temporal analysis output over the rolling frame buffer."""

    hand_velocity: dict[str, float] = field(default_factory=dict)  # per hand, px/sec of palm center
    hand_direction: dict[str, str] = field(default_factory=dict)  # "up"/"down"/"left"/"right"/"static"
    wrist_rotation_rate: dict[str, float] = field(default_factory=dict)  # deg/sec, signed
    rotation_direction: dict[str, str] = field(default_factory=dict)  # "clockwise"/"counterclockwise"/"none"
    active_movements: list[str] = field(default_factory=list)  # e.g. ["wave", "rotate_cw"]

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation."""
        return {
            "hand_velocity": self.hand_velocity,
            "hand_direction": self.hand_direction,
            "wrist_rotation_rate": self.wrist_rotation_rate,
            "rotation_direction": self.rotation_direction,
            "active_movements": self.active_movements,
        }


@dataclass
class DetectedObject:
    """A single YOLO detection: what it is, how confident, and where."""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1,y1,x2,y2 pixels
    center: tuple[int, int]  # px,py

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation."""
        return {
            "label": self.label,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
            "center": list(self.center),
        }


@dataclass
class FrameState:
    """The complete per-frame snapshot: everything detected, computed, and classified."""

    frame_index: int
    timestamp: float
    fps: float
    resolution: tuple[int, int]
    hands: list[HandState] = field(default_factory=list)
    arms: list[ArmState] = field(default_factory=list)
    motion: MotionState = field(default_factory=MotionState)
    objects: list[DetectedObject] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Return a fully JSON-serializable nested dict representation of the frame."""
        return {
            "frame_index": self.frame_index,
            "timestamp": self.timestamp,
            "fps": self.fps,
            "resolution": list(self.resolution),
            "hands": [h.to_dict() for h in self.hands],
            "arms": [a.to_dict() for a in self.arms],
            "motion": self.motion.to_dict(),
            "objects": [o.to_dict() for o in self.objects],
        }
