"""Find the match ball and follow it through the recording.

    python ball.py find  clip.mp4 --out results/top --people results/people
    python ball.py score --out results/top --people results/people [--test]
    python ball.py video clip.mp4 --out results/top --people results/people --to top.mp4

RF-DETR already knows "sports ball". It is shown enlarged tiles on every 5th
frame; a first path over those frames says where to look, once, in the frames
between. The path is solved over the whole clip at once: camera-compensated, with
"unknown" always allowed, and able to bridge a ball hidden behind somebody.
Colour is not used at all. OUT holds clip.json; everything slow is cached there.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import bench
import linker
import pitch
import scoring

EVERY = 5  # frames between full looks
LOW = 0.03  # detector score worth keeping
EVEN = 0.12  # detector score at which "ball" and "not the ball" are equally likely
BRIDGE = 45  # frames a hidden ball may be bridged
FILL = 15  # frames of a gap that are filled in as "estimated"
FRESH = 4.0  # evidence needed to start anew somewhere else
SOLID = 4.0  # evidence a stretch needs in total to be shown
TOP = 12  # candidates per frame
FEW = 5  # of them that enter the path search
CARRY = 150  # frames a ball may stay hidden with the same person
TURN = 3.0  # cost of a kick or bounce with nobody near
COMBO = "rfdetr-medium@1+bytetrack"


# ------------------------------------------------------------------ detection


def grid(width: int, height: int, columns: int = 3, rows: int = 2, margin: int = 60) -> list[tuple]:
    return [
        (max(0, width * c // columns - margin), max(0, height * r // rows - margin),
         min(width, width * (c + 1) // columns + margin), min(height, height * (r + 1) // rows + margin))
        for c in range(columns) for r in range(rows)
    ]


def window(x: float, y: float, width: int, height: int) -> tuple:
    """A tile of the same size as in `grid`, centred on a point."""
    w, h = width // 3 + 120, height // 2 + 60
    left, top = int(np.clip(x - w / 2, 0, width - w)), int(np.clip(y - h / 2, 0, height - h))
    return left, top, left + w, top + h


class Finder:
    def __init__(self):
        import rfdetr

        self.model, self.looks, self.seconds = rfdetr.RFDETRMedium(), 0, 0.0

    def __call__(self, image: np.ndarray, tiles: list[tuple]) -> np.ndarray:
        """Rows x, y, size, score."""
        began, rows = time.time(), []
        for a, b, c, d in tiles:
            found = self.model.predict(cv2.cvtColor(image[b:d, a:c], cv2.COLOR_BGR2RGB), threshold=LOW)
            keep = found.data["class_name"] == "sports ball"
            for (x1, y1, x2, y2), score in zip(found.xyxy[keep], found.confidence[keep]):
                rows.append((a + (x1 + x2) / 2, b + (y1 + y2) / 2, max(x2 - x1, y2 - y1), score))
        self.looks += len(tiles)
        self.seconds += time.time() - began
        return distinct(np.array(rows, np.float32).reshape(-1, 4))


def distinct(rows: np.ndarray) -> np.ndarray:
    """Best score first, the same thing seen in two tiles only once."""
    kept: list = []
    for r in rows[np.argsort(-rows[:, 3])]:
        if all(np.hypot(r[0] - k[0], r[1] - k[1]) > 0.6 * max(r[2], k[2]) for k in kept):
            kept.append(r)
    return np.array(kept[:TOP], np.float32).reshape(-1, 4)


def moving(before, now, after, back, ahead, boxes) -> np.ndarray:
    """Small things that moved on their own, not on a body: rows x, y, size, 0.

    `before` and `after` are laid over `now` first, so a turning camera moves nothing.
    """
    size = now.shape[::-1]
    change = np.minimum(*(
        cv2.absdiff(now, cv2.warpPerspective(im, m, size, borderMode=cv2.BORDER_REPLICATE))
        for im, m in ((before, back), (after, ahead))
    ))
    mask = cv2.morphologyEx((change > 25).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    for x1, y1, x2, y2 in boxes:  # the feet stay open, the ball is often there
        mask[max(0, int(y1)) : max(0, int(y2 - 0.12 * (y2 - y1))), max(0, int(x1)) : max(0, int(x2))] = 0
    count, _, stats, centre = cv2.connectedComponentsWithStats(mask)
    out = [
        (*centre[k], max(w, h), 0.0) for k in range(1, count)
        if 5 <= max(w := stats[k][2], h := stats[k][3]) <= 45 and stats[k][4] >= 0.35 * w * h >= 5
    ]
    return np.array(sorted(out, key=lambda r: -r[2])[:TOP], np.float32).reshape(-1, 4)


# ------------------------------------------------------------------- evidence


class Scene:
    """People and camera of the clip, from the player work; read only."""

    def __init__(self, tracks: dict, plane: np.ndarray, first: int = 0):
        self.tracks, self.plane, self.first = tracks, plane, first
        self.back = np.linalg.inv(plane)
        self.fits: dict = {}
        self.ratio = 1.0  # real ball size / size expected from people, see `measure`
        self.role: dict = {}  # {(track, frame): team, or -1 beyond the pitch}, from play.py

    @classmethod
    def load(cls, folder: Path) -> "Scene":
        tracks = scoring.load_tracks(folder / f"{COMBO}.csv")
        return cls(tracks, np.load(folder / "appearance" / "camera-v2.npy"),
                   json.loads((folder / "clip.json").read_text())["first"])

    def carry(self, points, old: int, new: int) -> np.ndarray:
        """Where fixed points seen in frame `old` are in frame `new`."""
        m = self.back[new - self.first] @ self.plane[old - self.first]
        points = np.asarray(points, float).reshape(-1, 2)
        return points @ m[:2, :2].T + m[:2, 2]

    def ball_size(self, frame: int, y: float) -> float | None:
        """Expected ball diameter at that height of the picture, from people's height."""
        if frame not in self.fits:
            self.fits[frame] = self._heights(frame)
        fit = self.fits[frame]
        return None if fit is None else max(4.0, 0.126 * self.ratio * max(fit[0] * y + fit[1], 30))

    def measure(self, candidates: dict) -> None:
        """Correct the expected size with the detections that are surely a ball."""
        self.ratio = 1.0
        found = [
            size / expected for f, rows in candidates.items() for x, y, size, score in rows
            if score >= 0.8 and (expected := self.ball_size(f, y))
        ]
        if len(found) >= 30:
            self.ratio = float(np.clip(np.median(found), 0.7, 1.5))

    def _heights(self, frame: int):
        boxes = np.array(list(self.tracks.get(frame, {}).values())).reshape(-1, 4)
        whole = (boxes[:, 1] > 3) & (boxes[:, 3] < 715) & (boxes[:, 0] > 3) & (boxes[:, 2] < 1277)
        boxes = boxes[whole]
        if len(boxes) < 4:
            return None
        foot, tall = boxes[:, 3], boxes[:, 3] - boxes[:, 1]
        slope, base = np.polyfit(foot, tall, 1)
        fit = slope * foot + base
        good = np.abs(tall - fit) < 0.35 * np.maximum(fit, 1)
        if good.sum() >= 4:
            slope, base = np.polyfit(foot[good], tall[good], 1)
        return float(slope), float(base)

    def holder(self, frame: int, x: float, y: float) -> int | None:
        """Track of the person whose feet are closest, if the ball is in their reach."""
        best, near = None, 0.5
        for track, (x1, y1, x2, y2) in self.tracks.get(frame, {}).items():
            tall = y2 - y1
            dx = max(x1 - x, 0, x - x2)
            dy = max(y1 - y, 0, y - y2)  # held in the hands counts, too
            gap = np.hypot(dx, dy) / tall + 0.2 * abs(y - y2) / tall
            if gap < near:
                best, near = track, gap
        return best


def painted_on(candidates: dict, fps: float, cell: int = 12) -> set:
    """Cells of the picture where something ball-like sits all the time: logos, clock."""
    where: dict = {}
    looks: dict = {}
    for frame, rows in candidates.items():
        part = int(frame / fps // 10)
        looks[part] = looks.get(part, 0) + 1
        for c in {(int(x // cell), int(y // cell)) for x, y, _, score in rows if score > 0}:
            where.setdefault(c, {}).setdefault(part, 0)
            where[c][part] += 1
    # The ball rests on one spot at times, but not for most of many 10 s parts.
    often = {c: sum(n >= 0.4 * looks[p] for p, n in seen.items()) for c, seen in where.items()}
    return {c for c, n in often.items() if n >= max(4, 0.4 * len(looks))}


def next_pitch(scene: Scene, frame: int, x: float, y: float) -> bool:
    """Is the nearest person one beyond our pitch, and the thing not in front of them?"""
    nearest, near = None, 0.6
    for track, (x1, y1, x2, y2) in scene.tracks.get(frame, {}).items():
        role, tall = scene.role.get((track, frame)), y2 - y1
        if role is None or (role == -1 and y2 - y < -0.1 * tall):  # below those feet is our pitch
            continue
        gap = np.hypot(max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2)) / tall
        if gap < near:
            nearest, near = role, gap
    return nearest == -1


def held_up(path: dict, scene: Scene, long: int = 30) -> set:
    """Frames in which the "ball" stays over the head of somebody outside the teams.

    A card does that for seconds; a ball flying past behind the referee does not.
    """
    out, runs = set(), {}
    for f in sorted(path):
        x, y = path[f][:2]
        for track, (x1, y1, x2, y2) in scene.tracks.get(f, {}).items():
            tall = y2 - y1
            if scene.role.get((track, f)) == 2 and y2 - y > 0.85 * tall and np.hypot(
                    max(x1 - x, 0, x - x2), max(y1 - y, 0)) < 0.3 * tall:
                run = runs.setdefault(track, [])
                if run and f - run[-1][0] > 5:
                    run.clear()
                run.append((f, (x - (x1 + x2) / 2) / tall, (y2 - y) / tall))
                last = np.array(run[-long:])
                if len(last) == long and np.ptp(last[:, 1:], axis=0).max() < 0.25:  # stays in place
                    out.update(int(n) for n in last[:, 0])
    return out


def evidence(rows: np.ndarray, scene: Scene, frame: int, painted=(), beyond=None, cell=12, outside=2.0) -> np.ndarray:
    """Log odds of each candidate being the match ball."""
    logit = lambda p: np.log(p / (1 - p))
    out = np.empty(len(rows))
    for k, (x, y, size, score) in enumerate(rows):
        e = -1.0 if score == 0 else float(np.clip(1.2 * (logit(min(score, 0.98)) - logit(EVEN)), -2, 3))
        expected = scene.ball_size(frame, y)
        if expected:
            # In the air it is closer than the ground at that height, so it looks bigger.
            apart = np.log2(size / expected)
            e -= 1.5 * max(0.0, -apart - 0.8, apart - 1.4)
        if beyond is not None and beyond[k]:
            e -= outside  # next pitch or behind the fence; a ball in the air can look so, too
        if scene.role and next_pitch(scene, frame, x, y):
            e -= 4.0
        if any((int(x // cell) + a, int(y // cell) + b) in painted for a in (-1, 0, 1) for b in (-1, 0, 1)):
            e = -10.0
        out[k] = e
    return out


# ----------------------------------------------------------------------- path


LOOKS = 0.7  # how much the judge of cut-outs counts


@dataclass(frozen=True)
class Rules:
    """What the path may use beyond the detections; switched off one by one to compare."""

    direction: bool = True  # a free ball keeps its way, turns need somebody near
    carry: bool = True  # a held or hidden ball moves along with its holder
    fence: bool = False  # a path may lead beyond the pitch, but never begin there
    size: bool = False  # expected size corrected by the confident detections
    both: bool = False  # keep only what forwards and backwards agree on


PLAIN = Rules(False, False, False, False, False)


def travel(distance, gap):
    """Log weight of moving `distance` ball diameters in `gap` frames, 0 = no move in one.

    Mostly slow, sometimes kicked: up to about 5 diameters (1.1 m) per frame.
    """
    slow, fast = 0.5 + 0.6 * gap, 1.0 + 5.0 * gap
    density = lambda d, g, s, f: 0.75 * np.exp(-0.5 * (d / s) ** 2) / s**2 / 2 + 0.25 * (d < f) / f**2
    chance = np.log(density(distance, gap, slow, fast) + 1e-9) - np.log(density(0.0, 1, 1.1, 6.0))
    return 0.5 * chance  # halved: a kicked ball is fast for many frames, not anew in each


def glide(miss, gap, speed):
    """Same scale as `travel`, for a ball `miss` diameters from where its way led."""
    width = 0.5 + 0.12 * gap + 0.12 * speed * gap
    chance = np.log(0.375 * np.exp(-0.5 * (miss / width) ** 2) / width**2 + 1e-9)
    # Never a bonus: clutter that lies still would collect it on every frame.
    return np.minimum(0.0, 0.5 * (chance - np.log(0.375 / 1.1**2 + 0.25 / 36)))


class Trail:
    """Growing table of (sighting, way it came), newest last."""

    FIELDS = dict(value=1, x=1, y=1, vx=1, vy=1, size=1, frame=1, holder=1, near=1, moving=1, number=1)

    def __init__(self):
        self.rows = np.empty((0, len(self.FIELDS)))
        self.at = {name: k for k, name in enumerate(self.FIELDS)}

    def __getitem__(self, name):
        return self.rows[:, self.at[name]]


def solve(candidates: dict, weights: dict, scene: Scene, rules: Rules = Rules(), beyond: dict | None = None,
          ahead: bool = True) -> list[tuple]:
    """Best sequence [(frame, candidate, stretch number, carried by)].

    Frames left out are unknown; `carried by` is who had the ball since the
    sighting before. Each sighting keeps its two best histories, because the way
    the ball came decides how it may go on. `ahead=False` solves backwards.
    """
    worth = {f: np.flatnonzero(w > -3)[np.argsort(-w[w > -3])][:FEW] for f, w in weights.items()}
    frames = sorted((f for f in candidates if len(worth[f])), reverse=not ahead)
    recent, held = Trail(), {}  # `held`: best sighting so far with each person
    history: list = []  # number -> (frame, candidate, number before, new stretch, carried by)
    idle, idle_from = 0.0, None
    for f in frames:
        rows, e = candidates[f][worth[f]].astype(float), weights[f][worth[f]]
        old = recent.rows[np.abs(f - recent["frame"]) <= BRIDGE]
        extra = [h for t, h in held.items() if BRIDGE < abs(f - h[6]) <= CARRY and t in scene.tracks.get(f, {})]
        table = Trail()
        table.rows = np.concatenate([old, np.array(extra).reshape(-1, old.shape[1])])
        start = np.full(len(rows), idle - FRESH)
        if rules.fence and beyond is not None:
            start -= 30.0 * beyond[f][worth[f]]
        people = [scene.holder(f, *r[:2]) for r in rows]
        near = np.array([p is not None for p in people])
        back = scene.back[f - scene.first]
        if len(table.rows):
            gap = np.abs(f - table["frame"])[:, None]
            size = np.maximum(6.0, (table["size"][:, None] + rows[None, :, 2]) / 2)
            here = np.stack([table["x"], table["y"]], 1) @ back[:2, :2].T + back[:2, 2]
            step = rows[None, :, :2] - here[:, None]
            link = travel(np.linalg.norm(step, axis=2) / size, gap)
            if rules.direction:
                way = np.stack([table["vx"], table["vy"]], 1) @ back[:2, :2].T
                miss = np.linalg.norm(step - way[:, None] * gap[..., None], axis=2) / size
                speed = np.linalg.norm(way, axis=1)[:, None] / size
                free = glide(miss, gap, speed)
                # A sudden turn needs a foot, a hand or a head at either end.
                touched = (table["near"][:, None] > 0) | near[None] | (gap > 5)
                link = np.where(table["moving"][:, None] > 0, np.maximum(free, link - TURN * ~touched), link)
            link = np.where(gap > BRIDGE, -np.inf, link)
            carried = np.full(link.shape, -1)
            for i in np.flatnonzero((table["holder"] >= 0) & (gap[:, 0] > 3)):
                who = int(table["holder"][i])
                box = scene.tracks.get(f, {}).get(who)
                if box is None:
                    continue
                x1, y1, x2, y2 = box
                dx = np.maximum(np.maximum(x1 - rows[:, 0], rows[:, 0] - x2), 0)
                if rules.carry:  # anywhere on the person: feet, hands, over the head
                    dy = np.maximum(np.maximum(y1 - rows[:, 1], rows[:, 1] - y2), 0)
                    along = travel(np.hypot(dx, dy) / size[i] + 1.0, np.minimum(gap[i], 5))
                else:
                    along = travel(np.hypot(dx, rows[:, 1] - y2) / size[i] + 1.0, gap[i])
                better = along > link[i]
                link[i], carried[i] = np.maximum(link[i], along), np.where(better, who, -1)
            total = table["value"][:, None] + link - 0.01 * (gap - 1)
        else:
            total = np.empty((0, len(rows)))
        new = []
        for k in range(len(rows)):
            options = [(float(start[k]), -1)] + [
                (float(total[i, k]), int(i)) for i in (np.argsort(-total[:, k])[:2] if len(total) else [])
            ]
            spot = scene.plane[f - scene.first] @ np.array([rows[k, 0], rows[k, 1], 1.0])
            for value, i in sorted(options, reverse=True)[: 2 if rules.direction else 1]:
                came = table.rows[i] if i >= 0 else None
                v, moving = np.zeros(2), 0
                if came is not None and carried[i, k] < 0:
                    v, moving = (spot[:2] - came[1:3]) / abs(f - came[6]), 1
                number = len(history)
                if came is None:
                    history.append((f, int(worth[f][k]), idle_from, True, -1))
                else:
                    history.append((f, int(worth[f][k]), int(came[10]), False, int(carried[i, k])))
                who = -1 if people[k] is None else people[k]
                new.append((value + e[k], spot[0], spot[1], *v, rows[k, 2], f, who, near[k], moving, number))
        new = np.array(new, float)
        for row in new:
            if row[7] >= 0 and rules.carry:
                last = held.get(int(row[7]))
                if last is None or row[0] >= last[0] - 0.01 * abs(f - last[6]):
                    held[int(row[7])] = row
        recent.rows = np.concatenate([old, new])
        top = new[new[:, 0].argmax()]
        if top[0] > idle:
            idle, idle_from = float(top[0]), int(top[10])
    out, at, stretch = [], idle_from, 0
    while at is not None:
        f, k, before, fresh, who = history[at]
        out.append((f, k, stretch, who if who >= 0 else None))
        at, stretch = before, stretch + fresh
    return out[::-1] if ahead else out


def scene_size(scene, f, y) -> float:
    return scene.ball_size(f, y) or 12.0


def carried_spot(scene, who, n, first, last, start, end):
    """Where a ball on `who` is in frame n: its place on the body changes evenly."""
    box = scene.tracks.get(n, {}).get(who)
    if box is None:
        return None
    part = (n - first) / (last - first)
    for f, (x, y) in ((first, start), (last, end)):  # it must be on the person at both ends
        a, b, c, d = scene.tracks.get(f, {}).get(who, box)
        if np.hypot(max(a - x, x - c, 0), max(b - y, y - d, 0)) > 1.5 * scene_size(scene, f, y):
            return None
    place = []
    for f, (x, y) in ((first, start), (last, end)):
        a, b, c, d = scene.tracks.get(f, {}).get(who, box)
        place.append(((x - a) / max(c - a, 1), (y - b) / max(d - b, 1)))
    u, v = ((1 - part) * np.array(place[0]) + part * np.array(place[1])).tolist()
    return box[0] + u * (box[2] - box[0]), box[1] + v * (box[3] - box[1])


def follow(candidates: dict, weights: dict, scene: Scene, rules: Rules = Rules(), beyond=None) -> dict:
    """{frame: (x, y, size, seen, carried by)}; frames without an entry are unknown."""
    path = one_way(candidates, weights, scene, rules, beyond, True)
    if rules.both:
        other = one_way(candidates, weights, scene, rules, beyond, False)
        path = {
            f: p for f, p in path.items()
            if f in other and np.hypot(p[0] - other[f][0], p[1] - other[f][1]) <= max(12, 1.5 * p[2])
        }
    fake = held_up(path, scene) if scene.role else set()
    return {f: p for f, p in path.items() if f not in fake}


def one_way(candidates, weights, scene, rules, beyond, ahead) -> dict:
    stretches: dict = {}
    for f, k, s, who in solve(candidates, weights, scene, rules, beyond, ahead):
        stretches.setdefault(s, []).append((f, k, who))
    out: dict = {}
    for points in stretches.values():
        if sum(weights[f][k] for f, k, _ in points) < SOLID:
            continue
        # Solved backwards, `who` belongs to the gap after a sighting, not before it.
        for n, ((f, k, mine), later) in enumerate(zip(points, points[1:] + [None])):
            x, y, size, _ = map(float, candidates[f][k])
            out[f] = (x, y, size, True, None)
            if later is None or later[0] - f <= 1:
                continue
            g, (x2, y2, size2, _) = later[0], map(float, candidates[later[0]][later[1]])
            who = (later[2] if ahead else mine) if rules.carry else None
            if who is None and g - f > FILL:
                continue
            for n in range(f + 1, g):
                part = (n - f) / (g - f)
                p = carried_spot(scene, who, n, f, g, (x, y), (x2, y2)) if who is not None else None
                if p is None and g - f <= FILL:
                    a, b = scene.carry((x, y), f, n)[0], scene.carry((x2, y2), g, n)[0]
                    p = (1 - part) * a + part * b
                if p is not None:
                    out[n] = (float(p[0]), float(p[1]), (1 - part) * size + part * size2, False, who)
    return out


# --------------------------------------------------------------------- caches


def save(path: Path, table: dict) -> None:
    frames = sorted(table)
    np.savez_compressed(path, frames=frames, counts=[len(table[f]) for f in frames],
                        rows=np.concatenate([table[f] for f in frames]))


def load(path: Path) -> dict:
    with np.load(path) as data:
        parts = np.split(data["rows"], np.cumsum(data["counts"])[:-1])
        return dict(zip(data["frames"].tolist(), parts))


def weigh(candidates: dict, scene: Scene, beyond: dict, clip: dict, rules: Rules = Rules()) -> dict:
    scene.ratio = 1.0
    if rules.size:
        scene.measure(candidates)
    painted = painted_on(candidates, clip["fps"])
    return {f: evidence(r, scene, f, painted, beyond.get(f), outside=0.5 if rules.fence else 2.0) for f, r in candidates.items()}


def is_beyond(image, rows, scene: Scene, frame: int) -> np.ndarray:
    lab, boxes = cv2.cvtColor(image, cv2.COLOR_BGR2LAB), list(scene.tracks.get(frame, {}).values())
    out = []
    for x, y, size, _ in rows:
        tall = (scene.ball_size(frame, y) or size) / 0.126  # as if somebody stood there
        spot = (x - tall / 6, y + size / 2 - tall, x + tall / 6, y + size / 2)
        out.append(bool(pitch.beyond(lab, spot, boxes)))
    return np.array(out, bool)


def find(video: str, out: Path, scene: Scene) -> None:
    clip = json.loads((out / "clip.json").read_text())
    first, count = clip["first"], clip["count"]
    coarse, full = out / "coarse.npz", out / "candidates.npz"
    finder = None
    if not coarse.exists():
        finder, table, flags = Finder(), {}, {}
        for n, image in bench.read_frames(video, first, count):
            if (n - first) % EVERY == 0:
                table[n] = finder(image, grid(image.shape[1], image.shape[0]))
                flags[n] = is_beyond(image, table[n], scene, n)
        save(coarse, table)
        save(out / "coarse-beyond.npz", flags)
        print(f"first look: {finder.looks} tiles, {finder.seconds:.0f} s", flush=True)
    if full.exists():
        return
    table, flags = load(coarse), load(out / "coarse-beyond.npz")
    path = follow(table, weigh(table, scene, flags, clip), scene, beyond=flags)
    known = np.array(sorted(path))
    finder = Finder()
    motion, queue = {}, []
    for n, image in bench.read_frames(video, first, count):
        if n not in table:
            tiles = []
            if n in path:
                tiles = [window(*path[n][:2], *image.shape[1::-1])]
            elif len(known):  # look where it was lost and where it comes back
                at = np.searchsorted(known, n)
                for g in {int(known[max(0, at - 1)]), int(known[min(at, len(known) - 1)])}:
                    if abs(g - n) <= BRIDGE:
                        x, y = scene.carry(path[g][:2], g, n)[0]
                        if -200 < x < image.shape[1] + 200 and -200 < y < image.shape[0] + 200:
                            tiles.append(window(x, y, *image.shape[1::-1]))
            table[n] = finder(image, tiles) if tiles else np.empty((0, 4), np.float32)
            flags[n] = is_beyond(image, table[n], scene, n)
        queue = queue[-2:] + [(n, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))]
        if len(queue) == 3:
            (a, before), (b, now), (c, after) = queue
            step = lambda old: np.linalg.solve(scene.plane[b - scene.first], scene.plane[old - scene.first])
            motion[b] = moving(before, now, after, step(a), step(c), scene.tracks.get(b, {}).values())
    save(full, table)
    save(out / "beyond.npz", flags)
    save(out / "motion.npz", motion)
    print(f"second look: {finder.looks} tiles, {finder.seconds:.0f} s", flush=True)


def paths(out: Path, scene: Scene, versions: dict | None = None, clean=None, judged: dict | None = None) -> dict:
    """judged: {frame: chance of each candidate to be a ball}, from ballness.py.

    {name: {frame: (x, y, size, seen, carried by)}} for the versions to compare."""
    clip = json.loads((out / "clip.json").read_text())
    table, flags = load(out / "candidates.npz"), load(out / "beyond.npz")
    if clean:  # takes away what is known not to be the ball
        kept = clean(table)
        same = {f: np.isin(table[f][:, 0] + 1j * table[f][:, 1], kept[f][:, 0] + 1j * kept[f][:, 1]) for f in table}
        flags = {f: v[same[f]] if f in same and len(v) == len(same[f]) else v for f, v in flags.items()}
        table = kept
    result = {}
    say = {}
    if judged:
        for f, rows in load(out / "candidates.npz").items():
            chance = np.clip(judged[f], 0.01, 0.99) if f in judged else np.full(len(rows), 0.5)
            say[f] = np.clip(LOOKS * np.log(chance / (1 - chance)), -4, 1)
            if clean:
                say[f] = say[f][same[f]]
    for name, rules in (versions or {"without physics": PLAIN, "with physics": Rules()}).items():
        weights = weigh(table, scene, flags, clip, rules)
        if say:
            weights = {f: w + say[f] for f, w in weights.items()}
        result[name] = follow(table, weights, scene, rules, flags)
    return result


# ---------------------------------------------------------------- measurement


def score(path: dict, labels: dict, first: int, last: int, fps: float) -> dict:
    """`labels`: {frame: [x, y] or None when out of view}; covered moments are left out."""
    visible = found = wrong = empty = false = 0
    miss: list = []
    for f, point in sorted(labels.items()):
        if not first <= f < last:
            continue
        if point is None:
            empty += 1
            false += f in path
            continue
        visible += 1
        ok = f in path and np.hypot(path[f][0] - point[0], path[f][1] - point[1]) <= max(12, 1.5 * path[f][2])
        found += ok
        wrong += f in path and not ok
        if not ok:
            miss.append((round(f / fps, 1), "wrong" if f in path else "unknown"))
    marks = [f for f in range(first, last) if f in path]
    gaps = np.diff([first - 1, *marks, last]) - 1
    return dict(visible=visible, found=100 * found / max(1, visible), wrong=100 * wrong / max(1, found + wrong),
                empty=empty, false=false, shown=100 * len(marks) / max(1, last - first),
                gap=float(gaps.max() / fps), miss=miss)


def report(versions: dict, labels: dict, first: int, last: int, fps: float) -> str:
    lines = ["| way | visible labels | found % | wrong ball % | shown when out of view | "
             "position given, % of time | longest gap s |", "| --- |" + " --- |" * 6]
    for name, path in versions.items():
        s = score(path, labels, first, last, fps)
        lines.append(f"| {name} | {s['visible']} | {s['found']:.0f} | {s['wrong']:.1f} | "
                     f"{s['false']} of {s['empty']} | {s['shown']:.0f} | {s['gap']:.1f} |")
    return "\n".join(lines) + f"\n\nmissed by the last one: {s['miss']}"


def ring(image: np.ndarray, spot) -> None:
    if spot is None:
        return
    x, y, size, seen = spot[:4]
    centre, radius = (int(round(x)), int(round(y))), int(max(11, 0.9 * size))
    if seen:
        cv2.circle(image, centre, radius, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(image, centre, radius, (0, 230, 255), 2, cv2.LINE_AA)
    else:
        for start in range(0, 360, 60):
            cv2.ellipse(image, centre, (radius, radius), 0, start, start + 30, (0, 170, 190), 2, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["find", "score", "video"])
    parser.add_argument("video", nargs="?")
    parser.add_argument("--out", required=True)
    parser.add_argument("--people", required=True, help="results folder of the player work")
    parser.add_argument("--labels", default="labels-top.json")
    parser.add_argument("--split", type=float, default=120, help="seconds; labels after it are the test")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--to")
    args = parser.parse_args()
    out, scene = Path(args.out), Scene.load(Path(args.people))
    clip = json.loads((out / "clip.json").read_text())
    fps, first, last = clip["fps"], clip["first"], clip["first"] + clip["count"]
    if args.command == "find":
        find(args.video, out, scene)
    elif args.command == "score":
        labels = {int(k): v for k, v in json.loads((out / args.labels).read_text()).items()}
        middle = first + round(args.split * fps)
        print(report(paths(out, scene), labels, *((middle, last) if args.test else (first, middle)), fps))
    else:
        import make_video

        to = Path(args.to).expanduser()
        if to.exists():
            raise SystemExit(f"{to} exists; not overwriting.")
        path = paths(out, scene, {"path": Rules()})["path"]
        make_video.write(args.video, to, [[first, last - 1]], path, fps, mark=ring)


if __name__ == "__main__":
    main()
