"""Who stands beyond the pitch? A cheap look at the ground in front of the feet.

In front of a player on the pitch there is only pitch down to the bottom of the
picture. In front of a spectator or somebody on the next pitch there is a board,
a wall or a fence, and then the pitch. Colour tone only, so shadows and light do
not matter; other people in the way are left out. When unsure: on the pitch.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import bench

EVERY = 10  # frames
UPPER = 0.6  # share of the picture, from the top, where such a board can be
ROWS = 40  # rows looked at per body height
BAND = 0.15  # body heights of something else between the feet and the pitch
TONE = 12  # distance in Lab colour tone that is not the same ground


def beyond(lab: np.ndarray, box, others) -> bool | None:
    """True: something stands between this person and the pitch. None: cannot tell."""
    x1, y1, x2, y2 = box
    tall, bottom = y2 - y1, lab.shape[0]
    top = int(y2 + 0.05 * tall)
    if bottom - top < 0.8 * tall:
        return None
    middle, half = (x1 + x2) / 2, max(3, (x2 - x1) / 4)
    left, right = int(max(0, middle - half)), int(min(lab.shape[1], middle + half + 1))
    bottom = min(bottom, top + int(10 * tall))
    if top >= UPPER * lab.shape[0]:
        return False
    strip = lab[top:bottom, left:right].astype(np.float32)
    free = np.ones(strip.shape[:2], np.float32)
    for a, b, c, d in others:
        free[max(0, int(b) - top) : max(0, int(d) + 3 - top),
             max(0, int(a) - left) : max(0, int(c) - left)] = 0
    size = (8, max(ROWS, round(ROWS * len(strip) / tall)))  # ROWS per body height
    strip = cv2.resize(strip, size, interpolation=cv2.INTER_AREA)
    open_ = cv2.resize(free, size, interpolation=cv2.INTER_AREA) > 0.99
    use = open_.mean(1) >= 0.5
    if use.sum() < ROWS / 2:
        return None
    strip[~open_] = np.nan
    rows = np.full((len(strip), 3), np.nan, np.float32)
    rows[use] = np.nanmedian(strip[use], 1)
    # Each row against the ground just in front of it: far grass may look paler than
    # near grass, but only a board or a wall changes the tone at once.
    step = int(0.4 * ROWS)
    if len(rows) <= 2 * step:
        return None
    front = np.lib.stride_tricks.sliding_window_view(rows[step:], step, axis=0)
    # Lower down it is an on-screen graphic or somebody passing the camera.
    upper = int(ROWS * (UPPER * lab.shape[0] - top) / tall)
    known = (~np.isnan(front[:, 0])).mean(1) >= 0.5
    ground = np.full((len(front), 3), np.nan, np.float32)
    ground[known] = np.nanmedian(front[known], 2)
    apart = rows[: len(front)] - ground
    line = apart[:, 0] > 20  # white paint
    other = (np.hypot(apart[:, 1], apart[:, 2]) > TONE) & ~line  # nan compares as False
    other[upper:] = False
    longest = run = 0
    for x in other:
        run = run + 1 if x else 0
        longest = max(longest, run)
    return bool(longest >= BAND * ROWS)


def votes(video: str, clip: dict, tracks: dict, cache: Path) -> np.ndarray:
    """Rows (frame, track, 1 beyond / 0 not), every EVERY frames."""
    if not cache.exists():
        out = []
        for number, image in bench.read_frames(video, clip["first"], clip["count"]):
            boxes = tracks.get(number, {})
            if (number - clip["first"]) % EVERY or not boxes:
                continue
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            for track, box in boxes.items():
                answer = beyond(lab, box, [b for t, b in boxes.items() if t != track])
                if answer is not None:
                    out.append((number, track, answer))
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, np.array(out, int).reshape(-1, 3))
    return np.load(cache)


def outside(pieces: list, votes: np.ndarray, around: int = 60) -> set:
    """Pieces of people beyond the pitch: at least 5 looks, 4 of 5 say so."""
    out = set()
    for k, p in enumerate(pieces):
        near = (votes[:, 1] == p.track) & (votes[:, 0] >= p.frames[0] - around)
        said = votes[near & (votes[:, 0] <= p.frames[-1] + around), 2]
        if len(said) >= 5 and said.mean() >= 0.8:
            out.add(k)
    return out
