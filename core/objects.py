"""Local object detection via YOLO-World (ultralytics), open-vocabulary via
text-prompt classes. Run every frame or every Nth frame if FPS needs
protecting. Model loads once at construction."""

from __future__ import annotations

from ultralytics import YOLO

import config
from core.models import DetectedObject


class ObjectDetector:
    """Wraps a YOLO-World model, throttled to every OBJECT_DETECT_EVERY_N_FRAMES frames.

    Open-vocabulary: the classes it looks for are a text-prompt list
    (config.OBJECT_VOCAB by default), not a fixed pretrained label set - swap
    them at runtime with update_vocab() to retarget detection.
    """

    def __init__(self, model_path: str = config.OBJECT_MODEL, vocab: list[str] | None = None) -> None:
        """Load the YOLO-World model once and set its initial vocabulary."""
        self.model = YOLO(model_path)
        self._frame_count = 0
        self._last_objects: list[DetectedObject] = []
        self._vocab_empty = False
        self.vocab: list[str] = []
        self.update_vocab(vocab if vocab is not None else config.OBJECT_VOCAB)

    def update_vocab(self, new_labels: list[str]) -> None:
        """Retarget detection to a new set of text-prompt classes, no reload needed.

        An empty list is handled specially: YOLO-World's set_classes([]) raises
        (it can't reshape a zero-element embedding tensor), so instead detect()
        just skips inference entirely and returns no detections - useful as the
        "detect nothing" preset for A/B testing without crashing.
        """
        self.vocab = list(new_labels)
        self._vocab_empty = len(self.vocab) == 0
        if not self._vocab_empty:
            self.model.set_classes(self.vocab)
        self._last_objects = []

    def detect(self, frame_bgr) -> list[DetectedObject]:
        """Run YOLO-World on frame_bgr and return DetectedObjects above OBJECT_CONF_THRESHOLD.

        On frames skipped per OBJECT_DETECT_EVERY_N_FRAMES, returns the last
        detection result unchanged rather than an empty list, so overlays/HUD
        don't flicker between real frames. Returns [] immediately, with no
        inference run, when the vocab is empty.
        """
        if self._vocab_empty:
            return []

        should_run = self._frame_count % max(1, config.OBJECT_DETECT_EVERY_N_FRAMES) == 0
        self._frame_count += 1
        if not should_run:
            return self._last_objects

        results = self.model(
            frame_bgr, verbose=False, conf=config.OBJECT_CONF_THRESHOLD, imgsz=config.OBJECT_INFERENCE_SIZE
        )[0]
        objects: list[DetectedObject] = []
        for box in results.boxes:
            label = results.names[int(box.cls[0])]
            if config.OBJECT_CLASSES_FILTER is not None and label not in config.OBJECT_CLASSES_FILTER:
                continue
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            objects.append(
                DetectedObject(
                    label=label,
                    confidence=float(box.conf[0]),
                    bbox=(x1, y1, x2, y2),
                    center=((x1 + x2) // 2, (y1 + y2) // 2),
                )
            )

        self._last_objects = objects
        return objects
