"""Follow one clicked player and check the shirt colours after trouble.

This runs on top of saved tracks. The follower learns what the clicked player
wears (torso with sleeves, and shorts, grass removed). While the followed box
overlaps another box it does not judge. Afterwards, or when the appearance
changes suddenly, it keeps the track, switches to a clearly better nearby box,
or stops and asks the user.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

# Parts of a player box as (left, top, right, bottom) fractions.
REGIONS = ((0.15, 0.16, 0.85, 0.48), (0.22, 0.48, 0.78, 0.68))
WEIGHTS = (0.6, 0.4)  # shirt, shorts
BINS = (12, 3, 3)  # hue, saturation, value
GRASS_BINS = (30, 8, 8)
MIN_PIXELS = 20
GALLERY = 60
FIRST_LOOK = 30  # clean frames learned after a click, before any overlap


@dataclass(frozen=True)
class Settings:
    keep: float = 0.55  # largest distance that still looks like the player
    margin: float = 0.10  # how much better a neighbour must be to switch
    ambiguity: float = 0.0  # after overlap, ask if a neighbour is this close
    overlap: float = 0.25  # covered share of the box that stops judging
    settle: int = 10  # clean frames needed before judging
    reach: float = 1.5  # neighbour search radius in box heights


def _bins(hsv: np.ndarray, bins) -> np.ndarray:
    h = hsv[..., 0].astype(int) * bins[0] // 180
    s = hsv[..., 1].astype(int) * bins[1] // 256
    v = hsv[..., 2].astype(int) * bins[2] // 256
    return (h * bins[1] + s) * bins[2] + v


def grass_colours(frames, boxes_per_frame, share: float = 0.9) -> np.ndarray:
    """Which colour bins are grass, from the lower half outside every box."""
    count = np.zeros(int(np.prod(GRASS_BINS)))
    for frame, boxes in zip(frames, boxes_per_frame):
        free = np.ones(frame.shape[:2], bool)
        free[: frame.shape[0] // 2] = False
        for x1, y1, x2, y2 in boxes:
            free[max(0, int(y1)) : int(y2) + 1, max(0, int(x1)) : int(x2) + 1] = False
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        count += np.bincount(_bins(hsv[free], GRASS_BINS), minlength=len(count))
    order = np.argsort(count)[::-1]
    taken = order[: np.searchsorted(np.cumsum(count[order]), share * count.sum()) + 1]
    grass = np.zeros(len(count), bool)
    grass[taken] = True
    return grass


def describe(frame: np.ndarray, box, grass: np.ndarray) -> np.ndarray:
    """Square-rooted colour histograms of the shirt and shorts; zeros if unusable."""
    x1, y1, x2, y2 = box
    parts = []
    for left, top, right, bottom in REGIONS:
        xa, xb = (max(0, int(x1 + f * (x2 - x1))) for f in (left, right))
        ya, yb = (max(0, int(y1 + f * (y2 - y1))) for f in (top, bottom))
        crop = frame[ya:yb, xa:xb]
        hist = np.zeros(int(np.prod(BINS)), np.float32)
        if crop.size:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
            hsv = hsv[~grass[_bins(hsv, GRASS_BINS)]]
            if len(hsv) >= MIN_PIXELS:
                counted = np.bincount(_bins(hsv, BINS), minlength=len(hist))
                hist = np.sqrt(counted / len(hsv)).astype(np.float32)
        parts.append(hist)
    return np.concatenate(parts)


def covered(box, others: np.ndarray) -> float:
    """Largest share of `box` hidden by any other box (the box itself excluded)."""
    if not len(others):
        return 0.0
    x1, y1, x2, y2 = box
    w = np.clip(np.minimum(others[:, 2], x2) - np.maximum(others[:, 0], x1), 0, None)
    h = np.clip(np.minimum(others[:, 3], y2) - np.maximum(others[:, 1], y1), 0, None)
    inter = w * h
    area = max((x2 - x1) * (y2 - y1), 1e-6)
    other = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    same = inter / np.maximum(area + other - inter, 1e-6) > 0.7
    return float(np.max(np.where(same, 0.0, inter / area)))


class Follower:
    """`tracks[frame][id] = box`; `looks[frame][id] = (histograms, covered share)`."""

    def __init__(self, tracks, looks, settings: Settings = Settings()):
        self.tracks, self.looks, self.set = tracks, looks, settings
        self.gallery: list[np.ndarray] = []  # grows with every click of this user
        self.last_frame = max(tracks)

    def distance(self, look: np.ndarray) -> float:
        known = np.stack(self.gallery)
        size = known.shape[1] // len(WEIGHTS)
        total = 0.0
        for i, weight in enumerate(WEIGHTS):
            part = slice(i * size, (i + 1) * size)
            similar = np.clip(known[:, part] @ look[part], 0, 1)
            total = total + weight * np.sqrt(1 - similar)
        return float(np.mean(np.sort(total)[:3]))

    def recent(self, frame: int, track: int) -> float | None:
        """Median distance of a track over its last clean frames."""
        seen = []
        for f in range(frame, frame - 3 * self.set.settle, -1):
            entry = self.looks.get(f, {}).get(track)
            if entry and entry[1] <= self.set.overlap and entry[0].any():
                seen.append(self.distance(entry[0]))
                if len(seen) == self.set.settle:
                    break
        return float(np.median(seen)) if seen else None

    def judge(self, frame: int, track: int, own: float, after_overlap: bool):
        """Return the track to continue with, or None to ask the user."""
        boxes = self.tracks[frame]
        x1, y1, x2, y2 = boxes[track]
        near = []
        for other, (a, b, c, d) in boxes.items():
            gap = np.hypot((a + c - x1 - x2) / 2, (b + d - y1 - y2) / 2)
            if other != track and gap <= self.set.reach * (y2 - y1):
                score = self.recent(frame, other)
                if score is not None:
                    near.append((score, other))
        best, other = min(near, default=(np.inf, None))
        if best <= self.set.keep and best < own - self.set.margin:
            return other
        if own > self.set.keep or (after_overlap and best - own < self.set.ambiguity):
            return None
        return track

    def follow(self, start: int, track: int):
        """Return ({frame: track shown}, last frame before the user is asked)."""
        entry = self.looks.get(start, {}).get(track)
        if entry and entry[0].any() and (entry[1] <= self.set.overlap or not self.gallery):
            self.gallery.append(entry[0])
        path = {start: track}
        learning, pending, missing = FIRST_LOOK, False, 0
        seen: deque = deque(maxlen=self.set.settle)
        for frame in range(start + 1, self.last_frame + 1):
            if track not in self.tracks.get(frame, {}):
                missing += 1
                if not any(track in self.tracks.get(f, {}) for f in range(frame + 1, frame + 90)):
                    return path, frame - 1
                seen.clear()
                pending = True
                continue
            path[frame] = track
            look, hidden = self.looks[frame][track]
            if hidden > self.set.overlap:
                seen.clear()
                pending = True
                if self.gallery:
                    learning = 0
                continue
            if not look.any():
                continue
            if learning and (not pending or not self.gallery):
                self.gallery = (self.gallery + [look])[-GALLERY:]
                learning -= 1
                pending = False
                continue
            seen.append(self.distance(look))
            if len(seen) < self.set.settle:
                continue
            own = float(np.median(seen))
            if pending or own > self.set.keep:
                chosen = self.judge(frame, track, own, pending)
                if chosen is None:
                    del path[frame]
                    return path, frame - 1
                track = path[frame] = chosen
                pending = False
                seen.clear()
        return path, self.last_frame
