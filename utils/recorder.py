"""Optional JSONL dump of FrameState, one line per frame, for offline replay
or feeding a downstream VLM later."""

from __future__ import annotations

import json
import os
from datetime import datetime

import config
from core.models import FrameState


class Recorder:
    """Toggleable session recorder: one FrameState.to_dict() per line while active."""

    def __init__(self) -> None:
        """Start in the not-recording state; no file is created until start()."""
        self._file = None
        self.path: str | None = None

    @property
    def is_recording(self) -> bool:
        """Return True if a session file is currently open."""
        return self._file is not None

    def start(self) -> str:
        """Open out/session_<timestamp>.jsonl and begin recording. Returns the file path."""
        if self.is_recording:
            return self.path
        os.makedirs(config.RECORDING_DIR, exist_ok=True)
        filename = datetime.now().strftime(config.RECORDING_FILENAME_FORMAT)
        self.path = os.path.join(config.RECORDING_DIR, filename)
        self._file = open(self.path, "w", encoding="utf-8")
        return self.path

    def write(self, frame_state: FrameState) -> None:
        """Append one FrameState as a JSON line. No-op if not currently recording."""
        if self._file is None:
            return
        self._file.write(json.dumps(frame_state.to_dict()))
        self._file.write("\n")

    def stop(self) -> None:
        """Close the current session file, if any."""
        if self._file is not None:
            self._file.close()
            self._file = None

    def toggle(self) -> bool:
        """Start if not recording, stop if recording. Returns the new is_recording state."""
        if self.is_recording:
            self.stop()
        else:
            self.start()
        return self.is_recording
