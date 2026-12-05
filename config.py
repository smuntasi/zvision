"""Every tunable constant for Z Vision lives here. No magic numbers elsewhere."""

# --- Camera / capture ---
CAMERA_INDEX = 0
REQUESTED_WIDTH = 1280
REQUESTED_HEIGHT = 720
MIRROR_HORIZONTAL = True
WINDOW_NAME = "Z Vision"

# --- MediaPipe Hands ---
HANDS_STATIC_IMAGE_MODE = False
HANDS_MAX_NUM_HANDS = 2
HANDS_MODEL_COMPLEXITY = 1
HANDS_MIN_DETECTION_CONFIDENCE = 0.6
HANDS_MIN_TRACKING_CONFIDENCE = 0.6

# --- MediaPipe Pose ---
POSE_MODEL_COMPLEXITY = 1
POSE_SMOOTH_LANDMARKS = True
POSE_MIN_DETECTION_CONFIDENCE = 0.6
POSE_MIN_TRACKING_CONFIDENCE = 0.6

# Run Pose every Nth frame to hold FPS if it's the bottleneck; Hands runs every frame.
POSE_EVERY_N_FRAMES = 1

# --- Finger curl mapping ---
# Mean interior joint angle (degrees) of a finger's joint chain is mapped onto
# curl 0..1 between these two reference angles. Straight human fingers measure
# close to 175-180 deg at rest; a tight fist typically bottoms out around 40-50 deg.
MAX_FINGER_ANGLE_DEG = 175.0  # fully extended -> curl 0.0
MIN_FINGER_ANGLE_DEG = 40.0  # fully curled -> curl 1.0
FINGER_EXTENDED_CURL_THRESHOLD = 0.35  # curl below this counts as "extended"

# The thumb closes mostly by rotating at the CMC saddle joint (near the wrist)
# rather than by bending at MCP/IP the way the other four fingers curl, so its
# joint angles don't sweep as low even when visibly tucked across the palm.
# Separate, shallower bounds keep its curl scale meaningful.
THUMB_MAX_ANGLE_DEG = 170.0  # fully extended -> curl 0.0
THUMB_MIN_ANGLE_DEG = 100.0  # tucked across palm -> curl 1.0
THUMB_EXTENDED_CURL_THRESHOLD = 0.4

# is_extended for the thumb is decided by this distance ratio instead (see
# build_hand_state) - angle-based curl stays numerically unstable under hand
# rotation even with the CMC joint included. THUMB_EXTENDED_CURL_THRESHOLD
# above still gates the continuous `curl` value's own extended/curled split,
# just not the thumb's is_extended flag.
THUMB_SPREAD_EXTENDED_RATIO = 0.4  # distance(thumb_tip, index_mcp) / distance(wrist, middle_mcp)

# Same distance ratio, remapped to a smooth 0..1 "curl-like" value for gesture
# confidence scoring (gestures.py) - reuses the robust distance signal instead
# of the thumb's unstable angle-based curl, for the same reason as is_extended.
THUMB_SPREAD_MIN_RATIO = 0.15  # fully tucked against palm -> pseudo-curl 1.0
THUMB_SPREAD_MAX_RATIO = 0.65  # fully spread out -> pseudo-curl 0.0

# --- Gestures ---
# Each pattern's "fingers" dict maps finger name -> expected extended (True)
# or curled (False). A finger omitted from "fingers" is a "don't care" (e.g.
# thumb/index in ok_sign/pinch, since pinching curves rather than cleanly
# curls or extends them). require_pinch/thumb_direction are hard gates: if
# present and not met, the pattern scores 0 regardless of finger match.
GESTURE_PATTERNS = {
    "fist": {"fingers": {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False}},
    "open_palm": {"fingers": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True}},
    "point": {"fingers": {"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False}},
    "peace": {"fingers": {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False}},
    "thumbs_up": {"fingers": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False}, "thumb_direction": "up"},
    "thumbs_down": {"fingers": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False}, "thumb_direction": "down"},
    "ok_sign": {"fingers": {"middle": True, "ring": True, "pinky": True}, "require_pinch": True},
    "pinch": {"fingers": {"middle": False, "ring": False, "pinky": False}, "require_pinch": True},
    "gun": {"fingers": {"thumb": True, "index": True, "middle": False, "ring": False, "pinky": False}},
    "three": {"fingers": {"thumb": False, "index": True, "middle": True, "ring": True, "pinky": False}},
    "four": {"fingers": {"thumb": False, "index": True, "middle": True, "ring": True, "pinky": True}},
    "call_me": {"fingers": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": True}},
    "rock": {"fingers": {"thumb": False, "index": True, "middle": False, "ring": False, "pinky": True}},
}
GESTURE_MIN_CONFIDENCE = 0.4  # below this, classify as "unknown" instead
THUMB_DIRECTION_Y_THRESHOLD = 0.4  # |thumb tip_direction.y| above this counts as clearly vertical

# --- Hand metrics ---
PINCH_DISTANCE_THRESHOLD = 0.055  # normalized thumb_tip<->index_tip distance
BBOX_PADDING_PX = 20
FACING_EDGE_ON_THRESHOLD = 0.3  # |palm_normal.z| below this -> "edge_on"

# --- Skeleton overlay ---
SKELETON_FINGER_COLORS = {  # BGR, one distinct hue per finger
    "thumb": (255, 0, 255),
    "index": (255, 255, 0),
    "middle": (0, 255, 0),
    "ring": (0, 165, 255),
    "pinky": (0, 0, 255),
}
SKELETON_PALM_COLOR = (200, 200, 200)  # BGR, MCP-to-MCP web connections
SKELETON_BONE_THICKNESS = 2
SKELETON_JOINT_COLOR = (255, 255, 255)  # BGR
# Joint circle radius scales with MediaPipe's relative depth z: nearer the
# camera (more negative z) draws bigger. These bounds are empirical, not a
# physical distance - tune against your own camera/lighting if it looks off.
SKELETON_Z_NEAR = -0.15  # closest observed z -> SKELETON_JOINT_RADIUS_MAX
SKELETON_Z_FAR = 0.02  # farthest observed z -> SKELETON_JOINT_RADIUS_MIN
SKELETON_JOINT_RADIUS_MIN = 3
SKELETON_JOINT_RADIUS_MAX = 9

SKELETON_ARM_COLOR = (255, 128, 0)  # BGR
SKELETON_ARM_THICKNESS = 4
SKELETON_ARM_JOINT_RADIUS = 7

SKELETON_LABEL_COLOR = (255, 255, 255)  # BGR
SKELETON_LABEL_FONT_SCALE = 0.35
SKELETON_ANGLE_COLOR = (0, 255, 255)  # BGR
SKELETON_ANGLE_FONT_SCALE = 0.4

# --- Grid overlay ---
GRID_SIZE = 8  # N x N cells over the hand+arm region
GRID_REGION_PADDING_PX = 40
GRID_LINE_COLOR = (100, 100, 100)  # BGR
GRID_LINE_THICKNESS = 1
GRID_LABEL_COLOR = (210, 210, 210)  # BGR
GRID_LABEL_FONT_SCALE = 0.35
GRID_HIGHLIGHT_PALM_COLOR = (0, 255, 255)  # BGR, cell containing the palm center
GRID_HIGHLIGHT_FINGERTIP_COLOR = (255, 0, 255)  # BGR, cells containing fingertips
GRID_HIGHLIGHT_ALPHA = 0.35

GRID_FULLFRAME_SIZE = 8  # N x N cells across the whole frame
GRID_FULLFRAME_COLOR = (55, 55, 55)  # BGR, dim so it reads as "faint"
GRID_FULLFRAME_THICKNESS = 1

HUD_DIRECTION_ARROWS = {"up": "^", "down": "v", "left": "<", "right": ">", "static": "--"}
HUD_ROTATION_LABELS = {"clockwise": "CW", "counterclockwise": "CCW", "none": "--"}

# --- HUD ---
HUD_PANEL_WIDTH = 430
HUD_LINE_HEIGHT = 20
HUD_PADDING = 10
HUD_FONT = "FONT_HERSHEY_SIMPLEX"
HUD_FONT_SCALE = 0.5
HUD_FONT_THICKNESS = 1
HUD_BG_COLOR = (0, 0, 0)  # BGR
HUD_ALPHA = 0.55
HUD_TEXT_COLOR = (255, 255, 255)  # BGR
HUD_HEADER_COLOR = (0, 255, 255)  # BGR
HUD_WARNING_COLOR = (0, 0, 255)  # BGR

# --- Motion (rolling frame buffer analysis) ---
MOTION_BUFFER_SIZE = 30  # N frames kept for motion analysis
MOTION_DIRECTION_WINDOW = 8  # frames used for direction/rotation-rate windows
MOTION_MOVEMENT_THRESHOLD_PX = 15  # net displacement below this over the window = "static"
MOTION_VELOCITY_ALPHA = 0.3  # EMA smoothing factor for hand velocity
MOTION_ROTATION_THRESHOLD_DEG_PER_SEC = 60.0  # |rate| below this = "none"
MOTION_WAVE_WINDOW_SEC = 1.5
MOTION_WAVE_MIN_REVERSALS = 3  # x-axis direction reversals within the window to count as a wave
MOTION_WAVE_MIN_DELTA_PX = 2  # ignore x deltas smaller than this as jitter, not a real reversal
MOTION_WAVE_OPENNESS_THRESHOLD = 0.5  # hand must be at least this open to count as waving
MOTION_REACH_Z_THRESHOLD = 0.02  # wrist z delta over the window to call it reach/retract

# --- Captioning (Claude Sonnet 5 vision, throttled) ---
CAPTION_MODEL = "claude-sonnet-5"
# Normalized (frame-diagonal-relative) distance between an object's bbox center
# and a hand's palm_center, below which they're described as "near" each other
# in the caption context. Tune against real footage - hands/objects at typical
# desk-webcam distance should land well inside this.
CAPTION_HAND_OBJECT_PROXIMITY_THRESHOLD = 0.15
CAPTION_INTERVAL_SEC = 2.0
CAPTION_MAX_TOKENS = 60
CAPTION_BAR_ALPHA = 0.6
CAPTION_BAR_COLOR = (0, 0, 0)  # BGR
CAPTION_BAR_PADDING = 10
CAPTION_LINE_HEIGHT = 22
CAPTION_MAX_LINES = 3
CAPTION_TEXT_COLOR = (255, 255, 255)  # BGR
CAPTION_FONT_SCALE = 0.55
CAPTION_THINKING_COLOR = (0, 255, 255)  # BGR

# --- Object detection (YOLO-World, open-vocabulary) ---
# "s" variant is the accuracy/speed balance point; step up to yolov8m-worldv2.pt
# if accuracy needs outweigh FPS, or down is not offered below "s" for World.
OBJECT_MODEL = "yolov8s-worldv2.pt"
# Text-prompt vocabulary YOLO-World is set to look for - this is what makes it
# open-vocabulary: swap this list (or call ObjectDetector.update_vocab) to
# retarget detection without retraining or re-downloading anything.
OBJECT_VOCAB = [
    "knife", "banana", "watermelon", "cutting board", "pan",
    "bowl", "spoon", "fork", "vegetable", "hand", "bottle", "cup",
]
# YOLO-World's confidence calibration differs from vanilla YOLOv8 - retune
# after live testing if boxes feel too permissive/strict.
OBJECT_CONF_THRESHOLD = 0.5
OBJECT_DETECT_EVERY_N_FRAMES = 1  # raise (e.g. 2) if FPS drops
OBJECT_INFERENCE_SIZE = 640  # lower (e.g. 480) to trade accuracy for FPS
OBJECT_CLASSES_FILTER = None  # or a list to restrict to e.g. ["knife", "banana"]
OBJECT_BOX_THICKNESS = 2
OBJECT_LABEL_FONT_SCALE = 0.5

# Preset vocab lists cycled by the 'v' keybind, for testing accuracy without
# editing config.py and restarting each time.
OBJECT_VOCAB_PRESETS = {
    "cooking": OBJECT_VOCAB,
    "general": ["person", "chair", "table", "laptop", "phone", "cup", "book", "bottle"],
    "empty": [],
}

# --- Recording ---
RECORDING_DIR = "out"
RECORDING_FILENAME_FORMAT = "session_%Y%m%d_%H%M%S.jsonl"

# --- Smoothing ---
SMOOTHING_METHOD = "one_euro"  # "one_euro" or "ema"
ONE_EURO_FREQ = 30.0
ONE_EURO_MIN_CUTOFF = 1.0
ONE_EURO_BETA = 0.3
ONE_EURO_D_CUTOFF = 1.0
EMA_ALPHA = 0.5  # fallback smoothing factor, higher = less smoothing
