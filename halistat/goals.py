"""Finds the goal frames in the picture, by their look from another recording of the same camera.

    python goals.py clip.mp4 --people results/x/people --out results/x/ball/goals.json

`data/goal-looks.npz` holds the edges of both goals. Used only where the same
camera place is known; another pitch needs its own two looks (two boxes drawn once).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import bench

HERE = Path(__file__).parent
CARRY = 30  # frames a sighting is carried by the camera map
SAME = (0.05, 0.1)  # one place by a goal, in shares of its width and height
ENOUGH = 0.38  # likeness; on the clip goals had 0.45-0.79, wrong places up to 0.30


def edges(image: np.ndarray) -> np.ndarray:
    """Bright thin things: posts, bar and net, whatever the light."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thin = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    return np.minimum(thin, 60).astype(np.uint8)


def look(image: np.ndarray, box, around: int = 8) -> np.ndarray:
    x1, y1, x2, y2 = box
    return edges(image)[max(0, y1 - around) : y2 + around, max(0, x1 - around) : x2 + around]


def best(image: np.ndarray, looks: list, scales=(0.85, 0.92, 1.0, 1.08, 1.17)) -> tuple:
    """(likeness, which goal, box) of the best place in the picture."""
    here, top = edges(image)[60:], (0.0, None, None)  # the caption covers the top
    for which, template in enumerate(looks):
        for scale in scales:
            small = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if small.shape[0] >= here.shape[0] or small.shape[1] >= here.shape[1]:
                continue
            _, value, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(here, small, cv2.TM_CCOEFF_NORMED))
            if value > top[0]:
                a = round(8 * scale)
                top = value, which, [x + a, y + 60 + a, x + small.shape[1] - a, y + 60 + small.shape[0] - a]
    return top


def find(video: str, clip: dict, looks: list, every: int = 15) -> list[dict]:
    """Every sighting of a goal, twice a second: carried further than a second or so, a box drifts off."""
    kept = []
    for n, image in bench.read_frames(video, clip["first"], clip["count"]):
        if (n - clip["first"]) % every:
            continue
        value, which, box = best(image, looks)
        if value >= ENOUGH:
            kept.append(dict(frame=n, box=[int(v) for v in box], goal=which, likeness=round(float(value), 2)))
    return kept


def place(box, spots) -> np.ndarray:
    """Where spots are in a goal: (0, 0) is its top left corner, (1, 1) the bottom right."""
    x1, y1, x2, y2 = box
    return (np.asarray(spots, float).reshape(-1, 2) - (x1, y1)) / (x2 - x1, y2 - y1)


def fixed(candidates: dict, found: list, share: float = 0.6, least: int = 40) -> list[list]:
    """[goal, x, y] of things that look like a ball and are always at the same place by a goal."""
    out = []
    for which in sorted({g["goal"] for g in found}):
        seen = [place(g["box"], candidates[g["frame"]][:, :2]) for g in found if g["goal"] == which and g["frame"] in candidates]
        if len(seen) < least:
            continue
        spots = np.concatenate(seen)
        left = spots[(np.abs(spots - 0.5) < 1).all(1)]
        near = lambda rows, c: (np.abs(rows - c) < SAME).all(1)
        while len(left):
            count = [near(left, c).sum() for c in left]
            c = np.median(left[near(left, left[int(np.argmax(count))])], 0)
            if np.mean([near(s, c).any() for s in seen]) < share:
                break
            out.append([which, *np.round(c, 3).tolist()])
            left = left[~near(left, c)]
    return out


def without(candidates: dict, found: list, spots: list, scene) -> dict:
    """The ball candidates less the fixed things by the goals."""
    if not found or not spots:
        return candidates
    when = np.array([g["frame"] for g in found])
    out = {}
    for f, rows in candidates.items():
        k = int(np.abs(when - f).argmin())
        g, mine = found[k], [s[1:] for s in spots if s[0] == found[k]["goal"]]
        if len(rows) and mine and abs(when[k] - f) <= CARRY:
            x1, y1, x2, y2 = g["box"]
            corners = scene.carry([(x1, y1), (x2, y2)], g["frame"], f)
            at = place(np.ravel(corners), rows[:, :2])
            rows = rows[~np.any([(np.abs(at - s) < SAME).all(1) for s in mine], 0)]
        out[f] = rows
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video")
    parser.add_argument("--people", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with np.load(HERE / "data" / "goal-looks.npz") as data:
        looks = [data[k] for k in sorted(data.files)]
    clip = json.loads((Path(args.people) / "clip.json").read_text())
    found = find(args.video, clip, looks)
    Path(args.out).write_text(json.dumps(found, indent=1))
    print(len(found), "sightings of a goal")


if __name__ == "__main__":
    main()
