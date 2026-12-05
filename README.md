# Z Vision

A real-time computer vision system that turns a laptop webcam feed into structured data about what a person's hands are doing: hand gestures, joint angles, motions like waving and reaching, which objects are nearby or being held, and a one-sentence AI caption of the scene.

Each frame becomes one `FrameState` object. It is drawn on screen as an overlay and can be recorded to JSONL for replay or as training data.

Demo video: coming soon.

## What it does

| Layer | What it produces | Built with |
|---|---|---|
| Tracking | 21 landmarks per hand (up to 2 hands), 33 body landmarks | MediaPipe Hands + Pose |
| Smoothing | Steady landmarks without lag | One-Euro filter per coordinate |
| Geometry | Finger curl, joint angles, palm direction and facing, roll/pitch/yaw, pinch, elbow angle, raised arm | NumPy |
| Gestures | 13 static gestures with confidence (fist, open palm, point, peace, thumbs up/down, OK, pinch, and more) | Rule-based scoring over finger states |
| Motion | Hand speed, direction, wrist rotation; wave, reach and retract | Rolling 30-frame buffer |
| Objects | Boxes for any object named in plain text | YOLO-World (open vocabulary) |
| Captions | One sentence describing what the person is doing | Claude vision API, background thread |
| Output | Skeleton, angle labels, grid and status overlay; JSONL session recording | OpenCV |

## How it works

```
webcam frame
  -> MediaPipe hands + pose landmarks
  -> One-Euro smoothing
  -> geometry (angles, curl, palm orientation)  -> gesture classifier
  -> motion tracker (rolling buffer)            -> wave / reach / retract
  -> YOLO-World objects
  -> FrameState  -> overlay, JSONL recorder, caption worker (async)
```

### Design notes

- **Smoothing.** Raw landmarks jitter too much for stable angle readings. A One-Euro filter (Casiez et al., 2012) smooths heavily when the hand moves slowly and lightly when it moves fast, so readings are steady without lagging behind quick movements.
- **Thumb extension uses distance, not angle.** The thumb's angle-based curl is numerically unstable when the hand rotates. A distance ratio, scaled by hand size, is stable.
- **Gesture scores are fitted to real hands.** A natural fist only reaches about 0.5 to 0.6 on the curl measure, because the knuckle joint barely bends. So each finger's match score is scaled around the extended/curled threshold rather than a naive 0-to-1 split.
- **Captions stay off the video loop.** The API call runs on a background thread, so the feed keeps its frame rate while a request is in flight.
  - Requests happen at most every 2 seconds, and only when the scene has changed. A coarse fingerprint of the gestures, objects and motions decides whether it has.
  - The model gets a compact text summary of the detections plus the frame, instead of raw JSON, which cuts tokens.
- **Swappable object vocabulary.** Presets (cooking, general, empty) change what YOLO-World looks for at runtime, without reloading the model.
- **One config file.** Every threshold and tunable value lives in `config.py`.

## Setup

Requires Python 3.11 (MediaPipe 0.10.9 does not support newer versions) and a webcam.

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The YOLO-World weights (`yolov8s-worldv2.pt`) and the CLIP text encoder download automatically on the first run.

Captions are optional. To turn them on, create a `.env` file with your Anthropic API key:

```
ANTHROPIC_API_KEY=your_key_here
```

Without a key, everything else runs and captioning is disabled.

## Usage

```bash
python main.py
```

| Key | Action |
|---|---|
| `q` / `Esc` | Quit |
| `h` | Toggle status panel |
| `s` | Toggle skeleton |
| `l` | Toggle landmark labels |
| `a` | Toggle joint angles |
| `g` / `f` | Toggle hand grid / full-frame grid |
| `o` | Toggle object boxes |
| `v` | Cycle object vocabulary preset |
| `c` | Toggle AI captions |
| `r` | Start / stop JSONL recording (saved to `out/`) |
| `Space` | Print the current FrameState as JSON |

## Recorded data

With recording on, each line of `out/session_YYYYMMDD_HHMMSS.jsonl` is one frame:

- frame index, timestamp, FPS, resolution
- per hand: landmarks (normalized and pixel coordinates), per-finger angles, curl and extension, palm center and normal, facing, roll/pitch/yaw, openness, pinch state, gesture and confidence
- per arm: elbow angle, whether it's raised
- motion: speed, direction, rotation, and active movements (for example `Right_wave`)
- detected objects with labels, confidence and boxes

## Project layout

```
main.py            main loop and key handling
config.py          every tunable constant
core/
  capture.py       webcam capture, mirroring, FPS
  tracking.py      MediaPipe hands + pose
  geometry.py      angles, curl, palm orientation -> HandState / ArmState
  gestures.py      rule-based gesture classifier
  motion.py        temporal analysis over a rolling buffer
  objects.py       YOLO-World detector
  captioning.py    caption prompt, scene-change gating, background worker
  models.py        FrameState and related dataclasses
overlay/           skeleton, grid, objects, HUD drawing
utils/
  smoothing.py     One-Euro filter
  recorder.py      JSONL session recorder
```

## Stack

Python, OpenCV, MediaPipe, Ultralytics YOLO-World, NumPy, Anthropic API
