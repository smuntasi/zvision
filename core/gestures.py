"""Rule-based static pose classification from a HandState's finger extension
pattern, pinch state, and thumb orientation.

Pure and importable without a camera - operates only on an already-built
HandState, no drawing, no MediaPipe.
"""

from __future__ import annotations

import numpy as np

import config
from core.geometry import distance
from core.models import HandLandmark, HandState

_FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


def _thumb_pseudo_curl(hand: HandState) -> float:
    """Distance-ratio-based 0..1 curl-like value for the thumb.

    Mirrors why is_extended uses distance instead of angle (see
    geometry.build_hand_state): the thumb's angle-based curl is numerically
    unstable under hand rotation, and that instability would otherwise leak
    into gesture confidence too.
    """
    wrist = hand.landmarks[HandLandmark.WRIST]
    middle_mcp = hand.landmarks[HandLandmark.MIDDLE_MCP]
    index_mcp = hand.landmarks[HandLandmark.INDEX_MCP]
    thumb_tip = hand.landmarks[HandLandmark.THUMB_TIP]

    hand_size = distance(wrist.xyz, middle_mcp.xyz)
    if hand_size < 1e-9:
        return 0.0 if hand.fingers["thumb"].is_extended else 1.0

    ratio = distance(thumb_tip.xyz, index_mcp.xyz) / hand_size
    span = config.THUMB_SPREAD_MAX_RATIO - config.THUMB_SPREAD_MIN_RATIO
    curl_like = (config.THUMB_SPREAD_MAX_RATIO - ratio) / span
    return float(np.clip(curl_like, 0.0, 1.0))


def _finger_match_score(hand: HandState, finger_name: str, expected_extended: bool) -> float:
    """[0, 1] score for how cleanly one finger matches an expected extended/curled state.

    Rescaled relative to the same threshold is_extended uses, not a raw 0..1
    split at 0.5: a natural fist's curl only reaches ~0.5-0.6 on this 3-joint
    average (the MCP joint barely bends even in a real fist - PIP/DIP do the
    work), so comparing raw curl symmetrically gives almost no separation
    between "curled" and "extended" right where it matters. Once curl crosses
    the threshold, the wrong hypothesis is cleanly ruled out (clipped to 0)
    instead of still picking up a diluted, misleading partial score.
    """
    if finger_name == "thumb":
        signal, threshold = _thumb_pseudo_curl(hand), config.THUMB_EXTENDED_CURL_THRESHOLD
    else:
        signal, threshold = hand.fingers[finger_name].curl, config.FINGER_EXTENDED_CURL_THRESHOLD

    if expected_extended:
        return float(np.clip(1.0 - signal / threshold, 0.0, 1.0))
    return float(np.clip((signal - threshold) / (1.0 - threshold), 0.0, 1.0))


def _pattern_score(hand: HandState, pattern: dict) -> float:
    """[0, 1] score for how well hand matches one gesture pattern, 0.0 if a hard gate fails.

    require_pinch/thumb_direction aren't just filters - they're each gesture's
    defining feature (the pinch touch, the vertical thumb), stronger evidence
    than the curl of the other, incidental fingers. Satisfying a gate earns a
    modest floor so e.g. a real pinch can't lose to fist just because fist's
    pattern happens to average in more coincidentally-curled fingers - but the
    floor stays small enough that a badly-mismatched pattern (e.g. "thumbs_up"
    on a hand whose thumb only geometrically *points* up while still curled)
    can't ride the gate alone to an inflated score.
    """
    has_gate = False

    if "require_pinch" in pattern:
        if hand.is_pinching != pattern["require_pinch"]:
            return 0.0
        has_gate = True

    if "thumb_direction" in pattern:
        # Direction alone isn't enough: a curled thumb's last segment can still
        # geometrically point "up" without this being a real thumbs-up/down.
        if not hand.fingers["thumb"].is_extended:
            return 0.0
        dy = hand.fingers["thumb"].tip_direction[1]  # image y: negative = up, positive = down
        wants_up = pattern["thumb_direction"] == "up"
        if wants_up and dy > -config.THUMB_DIRECTION_Y_THRESHOLD:
            return 0.0
        if not wants_up and dy < config.THUMB_DIRECTION_Y_THRESHOLD:
            return 0.0
        has_gate = True

    fingers = pattern["fingers"]
    finger_avg = float(np.mean([_finger_match_score(hand, name, expected) for name, expected in fingers.items()])) if fingers else 0.0

    if has_gate:
        return 0.3 + 0.7 * finger_avg
    return finger_avg


def classify_gesture(hand: HandState) -> tuple[str, float]:
    """Classify a HandState's static pose against config.GESTURE_PATTERNS.

    Returns (name, confidence). Falls back to ("unknown", best_score) when no
    pattern reaches config.GESTURE_MIN_CONFIDENCE - the score is still
    reported since "close but not confident" is more informative than 0.0.
    """
    best_name = "unknown"
    best_score = 0.0
    for name, pattern in config.GESTURE_PATTERNS.items():
        score = _pattern_score(hand, pattern)
        if score > best_score:
            best_score = score
            best_name = name

    if best_score < config.GESTURE_MIN_CONFIDENCE:
        return "unknown", best_score
    return best_name, best_score
