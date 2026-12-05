"""Semi-transparent on-screen text panel: metrics, gestures, FPS.

Renders the same information the SPACE key prints to console, but live on
every frame so the camera window is self-contained - no terminal needed.
"""

from __future__ import annotations

import cv2

import config
from core.models import FrameState

_FONT = getattr(cv2, config.HUD_FONT)


def _build_lines(frame_state: FrameState, recording: bool = False) -> list[tuple[str, tuple[int, int, int]]]:
    """Return (text, BGR color) lines to render, top to bottom."""
    lines: list[tuple[str, tuple[int, int, int]]] = []
    w, h = frame_state.resolution
    lines.append((f"FPS: {frame_state.fps:.1f}  Frame: {frame_state.frame_index}  Res: {w}x{h}", config.HUD_TEXT_COLOR))
    if recording:
        lines.append(("* REC", config.HUD_WARNING_COLOR))
    movements = ", ".join(frame_state.motion.active_movements) or "none"
    lines.append((f"Active movements: {movements}", config.HUD_TEXT_COLOR))

    if not frame_state.hands:
        lines.append(("No hand detected", config.HUD_WARNING_COLOR))
    for hand in frame_state.hands:
        lines.append((f"--- {hand.handedness} Hand ---", config.HUD_HEADER_COLOR))
        lines.append((f"Gesture: {hand.gesture} ({hand.gesture_confidence:.2f})", config.HUD_TEXT_COLOR))
        extended = ",".join(hand.extended_fingers) or "none"
        lines.append((f"Fingers: {hand.finger_count} [{extended}]", config.HUD_TEXT_COLOR))
        pinch_flag = " PINCHING" if hand.is_pinching else ""
        lines.append(
            (f"Openness: {hand.openness:.2f}  Pinch: {hand.pinch_distance:.3f}{pinch_flag}", config.HUD_TEXT_COLOR)
        )
        lines.append(
            (
                f"Roll/Pitch/Yaw: {hand.roll:.0f}/{hand.pitch:.0f}/{hand.yaw:.0f}  Facing: {hand.facing}",
                config.HUD_TEXT_COLOR,
            )
        )
        side = hand.handedness
        arrow = config.HUD_DIRECTION_ARROWS.get(frame_state.motion.hand_direction.get(side, "static"), "--")
        velocity = frame_state.motion.hand_velocity.get(side, 0.0)
        rotation = config.HUD_ROTATION_LABELS.get(frame_state.motion.rotation_direction.get(side, "none"), "--")
        rate = frame_state.motion.wrist_rotation_rate.get(side, 0.0)
        lines.append((f"Motion: {arrow} {velocity:.0f}px/s  {rotation} {rate:.0f}deg/s", config.HUD_TEXT_COLOR))

    if not frame_state.arms:
        lines.append(("No person detected", config.HUD_WARNING_COLOR))
    for arm in frame_state.arms:
        lines.append((f"--- {arm.side} Arm ---", config.HUD_HEADER_COLOR))
        raised = "Y" if arm.is_raised else "N"
        lines.append((f"Elbow: {arm.elbow_angle:.0f}deg  Ext: {arm.extension:.2f}  Raised: {raised}", config.HUD_TEXT_COLOR))

    return lines


def draw_hud(frame, frame_state: FrameState, recording: bool = False) -> None:
    """Draw the semi-transparent HUD panel onto frame (BGR, in place), top-left."""
    lines = _build_lines(frame_state, recording=recording)
    panel_height = config.HUD_PADDING * 2 + config.HUD_LINE_HEIGHT * len(lines)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (config.HUD_PANEL_WIDTH, panel_height), config.HUD_BG_COLOR, -1)
    cv2.addWeighted(overlay, config.HUD_ALPHA, frame, 1 - config.HUD_ALPHA, 0, frame)

    y = config.HUD_PADDING + config.HUD_LINE_HEIGHT - 6
    for text, color in lines:
        cv2.putText(frame, text, (config.HUD_PADDING, y), _FONT, config.HUD_FONT_SCALE, color, config.HUD_FONT_THICKNESS, cv2.LINE_AA)
        y += config.HUD_LINE_HEIGHT


def _wrap_text(text: str, max_width_px: int, font_scale: float) -> list[str]:
    """Greedy word-wrap text to fit max_width_px, measured with the HUD font."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        (width, _height), _baseline = cv2.getTextSize(candidate, _FONT, font_scale, 1)
        if width > max_width_px and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines[: config.CAPTION_MAX_LINES]


def draw_caption_bar(frame, caption: str, thinking: bool = False) -> None:
    """Draw the AI caption as a semi-transparent strip at the bottom of frame.

    Shows nothing if there's no caption yet and no request is in flight. While
    thinking, a small indicator is drawn even if a caption is already showing,
    so it's clear a fresher one is on the way without hiding the current text.
    """
    if not caption and not thinking:
        return

    h, w = frame.shape[:2]
    text = caption or "Generating caption..."
    max_width = w - config.CAPTION_BAR_PADDING * 2
    lines = _wrap_text(text, max_width, config.CAPTION_FONT_SCALE)
    bar_height = config.CAPTION_BAR_PADDING * 2 + config.CAPTION_LINE_HEIGHT * len(lines)
    y0 = h - bar_height

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y0), (w, h), config.CAPTION_BAR_COLOR, -1)
    cv2.addWeighted(overlay, config.CAPTION_BAR_ALPHA, frame, 1 - config.CAPTION_BAR_ALPHA, 0, frame)

    y = y0 + config.CAPTION_BAR_PADDING + config.CAPTION_LINE_HEIGHT - 6
    for line in lines:
        cv2.putText(frame, line, (config.CAPTION_BAR_PADDING, y), _FONT, config.CAPTION_FONT_SCALE, config.CAPTION_TEXT_COLOR, 1, cv2.LINE_AA)
        y += config.CAPTION_LINE_HEIGHT

    if thinking and caption:
        cv2.putText(frame, "* thinking...", (w - 130, y0 - 8), _FONT, 0.45, config.CAPTION_THINKING_COLOR, 1, cv2.LINE_AA)
