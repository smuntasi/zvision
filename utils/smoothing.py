"""Landmark jitter smoothing: One-Euro filter per coordinate, EMA as fallback.

Applied to raw MediaPipe landmarks before geometry.py runs - raw output is too
jittery for stable angle readouts.
"""

from __future__ import annotations

import math

import config


class OneEuroFilter:
    """One-Euro filter for a single scalar signal.

    Adaptively low-pass filters: slow, small movements get heavy smoothing;
    fast movements get less smoothing to avoid lag. See Casiez et al. 2012.
    """

    def __init__(
        self,
        freq: float = config.ONE_EURO_FREQ,
        min_cutoff: float = config.ONE_EURO_MIN_CUTOFF,
        beta: float = config.ONE_EURO_BETA,
        d_cutoff: float = config.ONE_EURO_D_CUTOFF,
    ) -> None:
        """Configure the filter's base frequency and smoothing parameters."""
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, timestamp: float) -> float:
        """Filter one new sample and return the smoothed value."""
        if self._t_prev is None:
            self._x_prev = x
            self._t_prev = timestamp
            return x

        dt = timestamp - self._t_prev
        if dt <= 0:
            dt = 1.0 / self.freq
        self._t_prev = timestamp

        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self._x_prev
        self._x_prev = x_hat
        return x_hat

    def reset(self) -> None:
        """Clear filter state, e.g. when the tracked landmark reappears after being lost."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


class EMAFilter:
    """Simple exponential moving average fallback for a single scalar signal."""

    def __init__(self, alpha: float = config.EMA_ALPHA) -> None:
        """Configure the smoothing factor; higher alpha means less smoothing."""
        self.alpha = alpha
        self._value: float | None = None

    def __call__(self, x: float, timestamp: float) -> float:
        """Filter one new sample and return the smoothed value. timestamp is unused."""
        del timestamp
        if self._value is None:
            self._value = x
        else:
            self._value = self.alpha * x + (1 - self.alpha) * self._value
        return self._value

    def reset(self) -> None:
        """Clear filter state, e.g. when the tracked landmark reappears after being lost."""
        self._value = None


def _make_filter() -> OneEuroFilter | EMAFilter:
    if config.SMOOTHING_METHOD == "ema":
        return EMAFilter()
    return OneEuroFilter()


class LandmarkSmoother:
    """Smooths a fixed-size set of (x, y, z) landmarks across frames.

    Keeps one filter per (landmark index, axis), so each coordinate has its
    own independent adaptive smoothing.
    """

    def __init__(self, num_landmarks: int) -> None:
        """Allocate num_landmarks * 3 independent per-axis filters."""
        self.num_landmarks = num_landmarks
        self._filters = [[_make_filter() for _ in range(3)] for _ in range(num_landmarks)]

    def smooth(
        self, landmarks: list[tuple[float, float, float]], timestamp: float
    ) -> list[tuple[float, float, float]]:
        """Filter one frame's landmarks and return the smoothed (x, y, z) list."""
        if len(landmarks) != self.num_landmarks:
            raise ValueError(f"expected {self.num_landmarks} landmarks, got {len(landmarks)}")
        smoothed = []
        for i, (x, y, z) in enumerate(landmarks):
            fx, fy, fz = self._filters[i]
            smoothed.append((fx(x, timestamp), fy(y, timestamp), fz(z, timestamp)))
        return smoothed

    def reset(self) -> None:
        """Reset all per-landmark filters, e.g. when this hand/pose was lost and reappeared."""
        for axis_filters in self._filters:
            for f in axis_filters:
                f.reset()
