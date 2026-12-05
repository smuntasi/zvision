"""Z Vision entry point: main loop and key handling.

Stage 1+2: mirrored webcam feed with raw MediaPipe hand/pose landmark dots
(superseded by the skeleton overlay below).
Stage 3: raw landmarks are smoothed and built into HandState/ArmState via
geometry.py, assembled into a FrameState each frame. SPACE prints it as JSON.
Stage 4: colored per-finger skeleton with joint/elbow angle annotations.
Stage 5: normalized coordinate grid over the hand+arm region, plus a faint
full-frame grid.
Stage 6: rule-based static gesture classification per hand.
Stage 7: temporal motion analysis (velocity, direction, wrist rotation,
wave/reach/retract) over a rolling frame buffer.
Stage 8: JSONL session recording, toggled with 'r'.
Stage 9: local YOLO-World open-vocabulary object detection, drawn before the
skeleton so hands render on top. 'v' cycles preset text-prompt vocabularies.
Stage 10: AI scene captioning (Claude Sonnet 5 vision) on a background thread,
throttled and scene-change-gated, toggled with 'c'.
"""

from __future__ import annotations

import json
import sys
import time

import cv2
from dotenv import load_dotenv

import config
from core.capture import Capture
from core.captioning import CaptionWorker
from core.geometry import build_arm_state, build_hand_state
from core.gestures import classify_gesture
from core.models import FrameState
from core.motion import MotionTracker
from core.objects import ObjectDetector
from core.tracking import Tracker
from overlay.grid import draw_fullframe_grid, draw_grid
from overlay.hud import draw_caption_bar, draw_hud
from overlay.objects import draw_objects
from overlay.skeleton import draw_skeleton
from utils.recorder import Recorder
from utils.smoothing import LandmarkSmoother

load_dotenv()

NUM_HAND_LANDMARKS = 21
NUM_POSE_LANDMARKS = 33
ARM_SIDES = ("Left", "Right")


def build_frame_state(
    frame_index: int,
    fps: float,
    resolution: tuple[int, int],
    tracking_result,
    hand_smoothers: dict[str, LandmarkSmoother],
    pose_smoother: LandmarkSmoother,
    timestamp: float,
) -> FrameState:
    """Smooth raw landmarks and build the full FrameState for this frame."""
    w, h = resolution
    hands = []
    for raw_points, (handedness, confidence) in zip(
        tracking_result.hand_landmarks, tracking_result.hand_handedness
    ):
        smoother = hand_smoothers.setdefault(handedness, LandmarkSmoother(NUM_HAND_LANDMARKS))
        smoothed = smoother.smooth(raw_points, timestamp)
        hand = build_hand_state(handedness, confidence, smoothed, w, h)
        hand.gesture, hand.gesture_confidence = classify_gesture(hand)
        hands.append(hand)

    arms = []
    if tracking_result.pose_landmarks:
        raw_xyz = [(x, y, z) for x, y, z, _v in tracking_result.pose_landmarks]
        visibilities = [v for _x, _y, _z, v in tracking_result.pose_landmarks]
        smoothed_xyz = pose_smoother.smooth(raw_xyz, timestamp)
        smoothed_pose = [(x, y, z, v) for (x, y, z), v in zip(smoothed_xyz, visibilities)]
        for side in ARM_SIDES:
            arm = build_arm_state(side, smoothed_pose, w, h)
            if arm is not None:
                arms.append(arm)

    return FrameState(
        frame_index=frame_index,
        timestamp=timestamp,
        fps=fps,
        resolution=resolution,
        hands=hands,
        arms=arms,
    )


def main() -> None:
    """Open the webcam, run Hands+Pose, build FrameState, draw the skeleton/HUD, handle keys."""
    capture = Capture()
    if not capture.is_opened():
        print(f"ERROR: could not open camera index {config.CAMERA_INDEX}", file=sys.stderr)
        sys.exit(1)

    tracker = Tracker()
    hand_smoothers: dict[str, LandmarkSmoother] = {}
    pose_smoother = LandmarkSmoother(NUM_POSE_LANDMARKS)
    motion_tracker = MotionTracker()
    object_detector = ObjectDetector()
    recorder = Recorder()
    try:
        caption_worker: CaptionWorker | None = CaptionWorker()
    except Exception as e:
        print(f"WARNING: captioning disabled - could not create Anthropic client: {e}", file=sys.stderr)
        print("Set ANTHROPIC_API_KEY in .env to enable captioning.", file=sys.stderr)
        caption_worker = None
    frame_index = 0
    show_hud = True
    show_skeleton = True
    show_labels = False
    show_angles = False
    show_grid = True
    show_fullframe_grid = False
    show_objects = True
    show_captions = caption_worker is not None
    vocab_preset_names = list(config.OBJECT_VOCAB_PRESETS.keys())
    vocab_preset_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                print("WARNING: failed to read frame from camera", file=sys.stderr)
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tracking_result = tracker.process(frame_rgb)

            frame_state = build_frame_state(
                frame_index,
                capture.fps,
                capture.resolution,
                tracking_result,
                hand_smoothers,
                pose_smoother,
                time.time(),
            )
            frame_state.motion = motion_tracker.update(frame_state)
            frame_state.objects = object_detector.detect(frame)

            if show_captions and caption_worker is not None:
                caption_worker.maybe_request(frame, frame_state)

            if recorder.is_recording:
                recorder.write(frame_state)

            if show_fullframe_grid:
                draw_fullframe_grid(frame)
            if show_grid:
                draw_grid(frame, frame_state)
            if show_objects:
                draw_objects(frame, frame_state)
            if show_skeleton:
                draw_skeleton(frame, frame_state, show_labels=show_labels, show_angles=show_angles)
            if show_hud:
                draw_hud(frame, frame_state, recording=recorder.is_recording)
            if show_captions and caption_worker is not None:
                draw_caption_bar(frame, caption_worker.caption, thinking=caption_worker.is_thinking)

            cv2.imshow(config.WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:  # 27 = ESC
                break
            if key == ord("h"):
                show_hud = not show_hud
            if key == ord("s"):
                show_skeleton = not show_skeleton
            if key == ord("l"):
                show_labels = not show_labels
            if key == ord("a"):
                show_angles = not show_angles
            if key == ord("g"):
                show_grid = not show_grid
            if key == ord("f"):
                show_fullframe_grid = not show_fullframe_grid
            if key == ord("o"):
                show_objects = not show_objects
            if key == ord("v"):
                vocab_preset_index = (vocab_preset_index + 1) % len(vocab_preset_names)
                preset_name = vocab_preset_names[vocab_preset_index]
                object_detector.update_vocab(config.OBJECT_VOCAB_PRESETS[preset_name])
                print(f"Object vocab preset: '{preset_name}' -> {object_detector.vocab}")
            if key == ord("c"):
                if caption_worker is None:
                    print("Captioning unavailable - no ANTHROPIC_API_KEY configured.", file=sys.stderr)
                else:
                    show_captions = not show_captions
            if key == ord("r"):
                if recorder.toggle():
                    print(f"Recording started: {recorder.path}")
                else:
                    print("Recording stopped")
            if key == ord(" "):
                print(json.dumps(frame_state.to_dict(), indent=2))

            frame_index += 1
    finally:
        recorder.stop()
        tracker.close()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
