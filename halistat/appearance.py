"""What a player looks like from head to shoes, measured on saved tracks.

Every few frames each clearly visible box gives one colour histogram per body
part, grass removed. A profile averages many samples. Nothing here looks at
faces, and only numbers are stored.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import bench
import follower

# (top, bottom, ((left, right), ...)) as fractions of the box.
PARTS = {
    "hair": (0.00, 0.10, ((0.25, 0.75),)),
    "shirt": (0.18, 0.44, ((0.28, 0.72),)),
    "sleeves": (0.18, 0.50, ((0.00, 0.26), (0.74, 1.00))),
    "shorts": (0.48, 0.64, ((0.22, 0.78),)),
    "legs": (0.66, 0.86, ((0.10, 0.90),)),
    "shoes": (0.88, 1.00, ((0.00, 1.00),)),
}
HUES, GREYS = 12, 6
# How well each part told other players of this match apart (selfcheck.py data;
# legs added nothing once the other parts were known).
WEIGHTS = np.array([0.17, 0.18, 0.26, 0.28, 0.00, 0.11])
SIZE = HUES * 4 + GREYS  # hue x 2 saturations x 2 brightnesses, then greys
MIN_PIXELS = 12
EVERY = 5  # frames between samples of one track
MAX_COVERED = 0.35  # the covering boxes are cut out before measuring
MIN_HEIGHT = 40


def histogram(hsv: np.ndarray) -> np.ndarray:
    """Colour histogram; dull or dark pixels count by brightness only."""
    h, s, v = (hsv[:, i].astype(float) for i in range(3))
    colourful = (s > 70) & (v > 50)
    out = np.zeros(SIZE, np.float32)
    place = h[colourful] * HUES / 180
    low = np.floor(place).astype(int)
    rest = 2 * (s[colourful] > 150) + (v[colourful] > 140)
    for hue, share in ((low, 1 - place + low), (low + 1, place - low)):
        out += np.bincount(hue % HUES * 4 + rest, share, SIZE).astype(np.float32)
    grey = HUES * 4 + v[~colourful].astype(int) * GREYS // 256
    out += np.bincount(grey, minlength=SIZE).astype(np.float32)
    return out / max(1, len(hsv))


def blockers(box, everyone: np.ndarray) -> np.ndarray:
    """Boxes touching this one, without the box itself or its double."""
    x1, y1, x2, y2 = box
    w = np.minimum(everyone[:, 2], x2) - np.maximum(everyone[:, 0], x1)
    h = np.minimum(everyone[:, 3], y2) - np.maximum(everyone[:, 1], y1)
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    area = (everyone[:, 2] - everyone[:, 0]) * (everyone[:, 3] - everyone[:, 1])
    union = (x2 - x1) * (y2 - y1) + area - inter
    return everyone[(inter > 0) & (inter / np.maximum(union, 1e-6) <= 0.7)]


def body(frame: np.ndarray, box, grass: np.ndarray, blocking=()) -> np.ndarray:
    """One histogram per body part; a part with too few pixels stays zero."""
    x1, y1, x2, y2 = box
    free = np.ones(frame.shape[:2], bool) if len(blocking) else None
    for a, b, c, d in blocking:
        free[max(0, int(b)) : int(d) + 1, max(0, int(a)) : int(c) + 1] = False
    out = np.zeros((len(PARTS), SIZE), np.float32)
    for i, (top, bottom, sides) in enumerate(PARTS.values()):
        ya, yb = (max(0, int(y1 + f * (y2 - y1))) for f in (top, bottom))
        pixels = []
        for left, right in sides:
            xa, xb = (max(0, int(x1 + f * (x2 - x1))) for f in (left, right))
            crop = frame[ya:yb, xa:xb]
            if crop.size:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                pixels.append(hsv.reshape(-1, 3) if free is None else hsv[free[ya:yb, xa:xb]])
        if pixels:
            hsv = np.concatenate(pixels)
            hsv = hsv[~grass[follower._bins(hsv, follower.GRASS_BINS)]]
            if len(hsv) >= MIN_PIXELS:
                out[i] = histogram(hsv)
    return out


def profile(parts: np.ndarray, heights: np.ndarray) -> np.ndarray:
    """Average samples (samples, parts, colours); bigger players count more."""
    usable = (parts.sum(2) > 0.5) * np.sqrt(heights)[:, None]
    total = (parts * usable[..., None]).sum(0)
    return total / np.maximum(usable.sum(0), 1e-6)[:, None]


def nearest(look: np.ndarray, known: np.ndarray) -> float:
    """Smallest distance from one profile to a stack of profiles.

    0 = same colours on every part, 1 = nothing in common.
    """
    if not len(known):
        return 1.0
    weights = WEIGHTS * ((look.sum(-1) > 0.5) & (known.sum(-1) > 0.5))
    total = weights.sum(-1)
    apart = np.sqrt(np.clip(1 - np.sqrt(known * look).sum(-1), 0, 1))
    score = (weights * apart).sum(-1) / np.maximum(total, 1e-6)
    return float(np.where(total < 0.5, 1.0, score).min())


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return nearest(a, b[None])


def extract(video: str, clip: dict, tracks: dict, dets: dict, cache: Path) -> dict:
    """Arrays with one row per sample; computed once, then read from `cache`."""
    if not cache.exists():
        first, count = clip["first"], clip["count"]
        sample = [
            (n, im) for n, im in bench.read_frames(video, first, count) if (n - first) % 150 == 0
        ]
        found = {n: d[d[:, 4] >= 0.3, :4] for n, d in dets.items()}
        grass = follower.grass_colours([i for _, i in sample], [found[n] for n, _ in sample])
        rows = defaultdict(list)
        for number, image in bench.read_frames(video, first, count):
            boxes = tracks.get(number, {})
            if (number - first) % EVERY or not boxes:
                continue
            table = np.array(list(boxes.values()))
            everyone = np.concatenate([table, found[number]])
            for track, box in zip(boxes, table):
                x1, y1, x2, y2 = box
                if y2 - y1 < MIN_HEIGHT or follower.covered(box, everyone) > MAX_COVERED:
                    continue
                crop = image[max(0, int(y1)) : int(y2), max(0, int(x1)) : int(x2)]
                if min(crop.shape[:2]) < 8:
                    continue
                rows["frame"].append(number)
                rows["track"].append(track)
                rows["height"].append(y2 - y1)
                rows["edge"].append(
                    x1 <= 2 or x2 >= image.shape[1] - 3 or y1 <= 2 or y2 >= image.shape[0] - 3
                )
                rows["parts"].append(body(image, box, grass, blockers(box, everyone)))
        cache.parent.mkdir(exist_ok=True)
        np.savez_compressed(cache, **{k: np.asarray(v) for k, v in rows.items()})
    with np.load(cache) as data:
        return {k: data[k] for k in data.files}
