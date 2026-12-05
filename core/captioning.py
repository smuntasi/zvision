"""AI scene captioning via Claude Sonnet 5 vision, throttled and non-blocking.

generate_caption() is the isolated, testable core: one frame + one FrameState
in, one sentence out. CaptionWorker wraps it with the throttling, scene-change
skip, and background-thread machinery needed to keep the API call off the
capture loop's critical path - the video feed must keep running at full FPS
while a caption request is in flight.
"""

from __future__ import annotations

import base64
import math
import sys
import threading
import time

import anthropic
import cv2

import config
from core.models import DetectedObject, FrameState, HandState


def _distance_norm(p1: tuple[int, int], p2: tuple[int, int], frame_w: int, frame_h: int) -> float:
    """Euclidean pixel distance between p1/p2, normalized by the frame diagonal."""
    diag = math.hypot(frame_w, frame_h)
    if diag < 1e-9:
        return float("inf")
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1]) / diag


def _object_hand_relation(obj: DetectedObject, hands: list[HandState], frame_w: int, frame_h: int) -> str | None:
    """'near {side} hand, gripped/not gripped' for the nearest hand within the
    proximity threshold, or None if no hand is close enough - the relation is
    omitted from the object's line entirely in that case.

    "Gripped" reuses HandState.is_pinching (thumb-index touching) as the
    existing signal for a closed grip - not a new heuristic, just distance
    gating an already-computed field.
    """
    best: tuple[float, HandState] | None = None
    for hand in hands:
        d = _distance_norm(obj.center, (hand.palm_center.px, hand.palm_center.py), frame_w, frame_h)
        if best is None or d < best[0]:
            best = (d, hand)
    if best is None or best[0] > config.CAPTION_HAND_OBJECT_PROXIMITY_THRESHOLD:
        return None
    _dist, hand = best
    grip = "gripped" if hand.is_pinching else "not gripped"
    return f"near {hand.handedness.lower()} hand, {grip}"


def _hand_object_relation(hand: HandState, objects: list[DetectedObject], frame_w: int, frame_h: int) -> str:
    """'gripping "X"' / 'near "X"' for the nearest object within the proximity
    threshold, or 'holding nothing' if none is close enough - always present,
    unlike the object-side relation, so every hand line reads as a complete
    thought even with nothing nearby."""
    best: tuple[float, DetectedObject] | None = None
    for obj in objects:
        d = _distance_norm((hand.palm_center.px, hand.palm_center.py), obj.center, frame_w, frame_h)
        if best is None or d < best[0]:
            best = (d, obj)
    if best is None or best[0] > config.CAPTION_HAND_OBJECT_PROXIMITY_THRESHOLD:
        return "holding nothing"
    _dist, obj = best
    verb = "gripping" if hand.is_pinching else "near"
    return f'{verb} "{obj.label}"'


def build_caption_context(frame_state: FrameState) -> str:
    """Build a compact, structured text block from frame_state for the caption
    prompt - not the raw JSON (too verbose/expensive). Sections with nothing
    detected are omitted entirely rather than printed as empty, to save tokens.
    """
    frame_w, frame_h = frame_state.resolution
    sections: list[str] = []

    if frame_state.hands:
        lines = ["HANDS:"]
        for hand in frame_state.hands:
            direction = frame_state.motion.hand_direction.get(hand.handedness, "static")
            move_part = f", moving {direction}" if direction not in ("static", None) else ""
            relation = _hand_object_relation(hand, frame_state.objects, frame_w, frame_h)
            lines.append(
                f"- {hand.handedness} hand: gesture={hand.gesture} "
                f"({hand.gesture_confidence:.2f}){move_part}, {relation}"
            )
        sections.append("\n".join(lines))

    if frame_state.objects:
        lines = ["OBJECTS DETECTED:"]
        for obj in frame_state.objects:
            relation = _object_hand_relation(obj, frame_state.hands, frame_w, frame_h)
            suffix = f" — {relation}" if relation else ""
            lines.append(f"- {obj.label} ({obj.confidence:.2f}){suffix}")
        sections.append("\n".join(lines))

    if frame_state.arms:
        lines = ["ARMS:"]
        for arm in frame_state.arms:
            raised = ", raised" if arm.is_raised else ""
            lines.append(f"- {arm.side} arm: elbow angle {arm.elbow_angle:.0f}°{raised}")
        sections.append("\n".join(lines))

    if frame_state.motion.active_movements:
        sections.append("MOTION:\n- Active movements: " + ", ".join(frame_state.motion.active_movements))

    return "\n\n".join(sections)


def _scene_hash(frame_state: FrameState) -> tuple:
    """Coarse fingerprint of 'what's happening', used to skip captioning a static scene.

    Deliberately coarse - no positions, just gesture/object labels and motion
    state - so per-frame jitter doesn't retrigger a call every 2 seconds.
    """
    gestures = tuple(sorted((h.handedness, h.gesture) for h in frame_state.hands))
    objects = tuple(sorted(o.label for o in frame_state.objects))
    movements = tuple(sorted(frame_state.motion.active_movements))
    directions = tuple(sorted(frame_state.motion.hand_direction.items()))
    return (gestures, objects, movements, directions)


def _request(frame_bgr, frame_state: FrameState, client: anthropic.Anthropic) -> anthropic.types.Message:
    """Build and send the actual captioning request; returns the full API response
    (so callers can read both the text and response.usage's token counts)."""
    ok, buffer = cv2.imencode(".jpg", frame_bgr)
    if not ok:
        raise ValueError("failed to JPEG-encode frame for captioning")
    image_b64 = base64.standard_b64encode(buffer).decode("utf-8")

    context = build_caption_context(frame_state)
    prompt = (
        f"Structured detection data for this frame:\n{context}\n\n"
        "Using both the image and the detection data above, describe in ONE "
        "short sentence what the person is doing. Prioritize the detection "
        "data for object names and hand state — use the image mainly to "
        "understand the overall action and context, not to re-identify "
        "objects already listed."
    )

    return client.messages.create(
        model=config.CAPTION_MODEL,
        max_tokens=config.CAPTION_MAX_TOKENS,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    )


def generate_caption(frame_bgr, frame_state: FrameState, client: anthropic.Anthropic | None = None) -> str:
    """Call Claude with frame_bgr + a compact context summary; return one short sentence.

    Testable in isolation - pass any BGR frame and FrameState, no camera or
    live loop required. Raises on API/encoding failure; callers decide how to
    degrade (CaptionWorker keeps the last good caption rather than blanking it).
    """
    response = _request(frame_bgr, frame_state, client or anthropic.Anthropic())
    return next((block.text for block in response.content if block.type == "text"), "").strip()


class CaptionWorker:
    """Throttled, background-thread captioner. Main loop calls maybe_request() every
    frame and reads .caption/.is_thinking whenever it wants - never blocks either way.
    """

    def __init__(self) -> None:
        """Create the Anthropic client once; ANTHROPIC_API_KEY is read from the environment."""
        self._client = anthropic.Anthropic()
        self._lock = threading.Lock()
        self._latest_caption = ""
        self._in_flight = False
        self._last_call_time = 0.0
        self._last_scene_hash: tuple | None = None

    @property
    def caption(self) -> str:
        """The most recent successful caption, or '' if none has landed yet."""
        with self._lock:
            return self._latest_caption

    @property
    def is_thinking(self) -> bool:
        """True while a caption request is in flight."""
        with self._lock:
            return self._in_flight

    def maybe_request(self, frame_bgr, frame_state: FrameState) -> None:
        """Call every frame from the main loop. Fires a background API call only when
        throttled by CAPTION_INTERVAL_SEC AND the scene has meaningfully changed;
        otherwise this is a cheap no-op that never blocks.
        """
        if self._in_flight:
            return
        now = time.time()
        if now - self._last_call_time < config.CAPTION_INTERVAL_SEC:
            return
        scene_hash = _scene_hash(frame_state)
        if scene_hash == self._last_scene_hash:
            return

        self._last_call_time = now
        self._last_scene_hash = scene_hash
        frame_copy = frame_bgr.copy()  # outlive this call; the main loop's buffer moves on next frame
        with self._lock:
            self._in_flight = True
        threading.Thread(target=self._run, args=(frame_copy, frame_state), daemon=True).start()

    def _run(self, frame_bgr, frame_state: FrameState) -> None:
        try:
            caption = generate_caption(frame_bgr, frame_state, client=self._client)
            with self._lock:
                self._latest_caption = caption
        except anthropic.RateLimitError as e:
            print(f"WARNING: caption request rate-limited: {e}", file=sys.stderr)
        except anthropic.APIStatusError as e:
            print(f"WARNING: caption API error ({e.status_code}): {e.message}", file=sys.stderr)
        except anthropic.APIConnectionError as e:
            print(f"WARNING: caption API connection error: {e}", file=sys.stderr)
        except Exception as e:  # noqa: BLE001 - last-resort guard so a bad frame/response never kills the thread
            print(f"WARNING: captioning failed: {e}", file=sys.stderr)
        finally:
            with self._lock:
                self._in_flight = False
