"""A slow, careful look (SAM 2.1, Apache-2.0) at the few moments that stay unclear.

Where the followed player's path breaks off next to other people, everybody
close by is outlined in a clean frame and followed through the crowd. Whoever
comes out is then followed back. Only if both ways agree is it used as evidence
for the linker; otherwise the moment stays uncertain.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

import bench
import linker

STEP, REACH, PEOPLE = 2, 80, 4  # frame step, frames looked ahead, people outlined
WIDE, TALL, SIZE = 5.0, 3.2, 512  # window in body heights, model input
AGREE = 0.6  # overlap of outline and box that counts as the same person


def overlap(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if min(w, h) <= 0:
        return 0.0
    area = lambda q: (q[2] - q[0]) * (q[3] - q[1])
    return w * h / (area(a) + area(b) - w * h)


class Looker:
    def __init__(self, video: str, clip: dict, match: linker.Match, weights: Path):
        import torch
        from sam2.build_sam import build_sam2_video_predictor

        self.m, self.torch = match, torch
        self.images = {
            n: cv2.imencode(".jpg", im, [1, 95])[1] for n, im in
            bench.read_frames(video, clip["first"], clip["count"]) if (n - clip["first"]) % STEP == 0
        }
        self.model = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_s.yaml", str(weights),
            device="mps" if torch.backends.mps.is_available() else "cpu",
            hydra_overrides_extra=[f"++model.image_size={SIZE}"],
        )
        self.frames_done, self.seconds = 0, 0.0

    def clean(self, frame: int) -> dict:
        """{piece: box} of everybody clearly visible in this frame."""
        at = np.flatnonzero((self.m.start <= frame) & (self.m.end >= frame))
        return {int(k): self.m.tracks[frame][self.m.pieces[k].track] for k in at}

    def follow(self, frames: list, target: int):
        """Follow `target` and its neighbours along `frames`: {piece: {frame: box}}."""
        begin, there = frames[0], self.clean(frames[0])
        x1, y1, x2, y2 = there[target]
        tall, middle = y2 - y1, np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        far = lambda b: abs((b[0] + b[2]) / 2 - middle[0]) + abs((b[1] + b[3]) / 2 - middle[1])
        near = sorted(there, key=lambda k: (k != target, far(there[k])))[:PEOPLE]
        near = [k for k in near if far(there[k]) < WIDE * tall / 2]
        w, h = int(WIDE * tall), int(TALL * tall)
        plane, origin = self.m.plane, {}
        with tempfile.TemporaryDirectory() as folder:
            for n, f in enumerate(frames):  # the window stays on the same spot of the pitch
                back = np.linalg.inv(plane[f - self.m.first]) @ plane[begin - self.m.first]
                x, y = (linker.move(back, middle) - (w / 2, h / 2)).astype(int)
                origin[f] = (x, y)
                shift = np.float32([[1, 0, -x], [0, 1, -y]])
                image = cv2.imdecode(self.images[f], 1)
                cv2.imwrite(f"{folder}/{n:05d}.jpg", cv2.warpAffine(image, shift, (w, h)), [1, 97])
            state = self.model.init_state(folder, offload_video_to_cpu=True)
        x, y = origin[begin]
        for k in near:
            self.model.add_new_points_or_box(
                state, 0, k, box=np.array(there[k], np.float32) - (x, y, x, y)
            )
        out: dict = {k: {} for k in near}
        for n, ids, masks in self.model.propagate_in_video(state):
            for k, mask in zip(ids, (masks[:, 0] > 0).cpu().numpy()):
                ys, xs = np.nonzero(mask)
                if len(ys) > 40:
                    x, y = origin[frames[n]]
                    out[k][frames[n]] = (xs.min() + x, ys.min() + y, xs.max() + x, ys.max() + y)
        return out

    def comes_out(self, seen: dict, start: int, exclude: set) -> tuple | None:
        """(piece, frame) of the first clean piece the outline settles on."""
        votes: dict = {}
        for f, box in seen.items():
            for k, other in self.clean(f).items():
                if k not in exclude and abs(f - start) > STEP and overlap(box, other) >= AGREE:
                    votes.setdefault(k, []).append(f)
        settled = [(abs(fs[2] - start), k, fs[2]) for k, fs in votes.items() if len(fs) >= 3]
        return min(settled)[1:] if settled else None

    def look(self, piece: int, ahead: bool) -> dict:
        """Who does `piece` become after (or was before) the crowd at its end?"""
        began, m = time.time(), self.m
        grid = lambda f, up: f + (-(f - m.first) % STEP if up else -((f - m.first) % STEP))
        start = grid(int(m.end[piece]), False) if ahead else grid(int(m.start[piece]), True)
        way = STEP if ahead else -STEP
        frames = [f for f in range(start, start + way * (REACH // STEP + 1), way) if f in self.images]
        found = self.follow(frames, piece)
        self.frames_done += len(frames)
        result = {"piece": int(piece), "ahead": bool(ahead), "to": None, "agree": False}
        out = self.comes_out(found[piece], start, {piece})
        if out:
            other, at = out
            # A few frames further on the two are better separated.
            at = grid(int(np.clip(at, m.start[other], m.end[other])), False)
            if at < m.start[other]:
                at += STEP
            back = [f for f in range(at, start - way, -way) if f in self.images]
            again = self.follow(back, other)[other]
            self.frames_done += len(back)
            box = again.get(start)
            here = self.clean(start)
            best = max(here, key=lambda k: overlap(box, here[k])) if box else None
            result["to"] = int(other)
            result["agree"] = bool(best == piece and overlap(box, here[piece]) >= AGREE)
        self.seconds += time.time() - began
        return result


def breaks(player: linker.Player) -> list[tuple]:
    """(piece, ahead) at both ends of every stretch where the player is not shown."""
    m, out = player.m, []
    keep = [k for k in player.path if player.likely[k] >= 0.5]
    joined = set(zip(player.path, player.path[1:]))
    for a, b in zip(keep, keep[1:] + [None]):
        if b is not None and (a, b) in joined and m.start[b] - m.end[a] <= linker.NEAR:
            continue
        out += [(a, True)] + ([(b, False)] if b is not None else [])
    def inside(k, frame):
        x1, _, x2, _ = m.tracks[frame][m.pieces[k].track]
        return x1 > 5 and x2 < 1275  # otherwise the player walked out of the picture
    return [(k, up) for k, up in out if inside(k, int(m.end[k] if up else m.start[k]))]


def evidence(results: list) -> dict:
    """{(piece before, piece after)} on which both ways agreed."""
    return {
        (r["piece"], r["to"]) if r["ahead"] else (r["to"], r["piece"])
        for r in results if r["agree"]
    }


def run(video, clip: dict, match, weights: Path, players: list, cache: Path, minutes: float = 15):
    """Look at the breaks of every player's path until none are new or time is up.

    `players` are functions that solve one player with the links known so far.
    Results are kept in `cache`; an existing file is used as it is. Moments in
    other caches of the same folder are not looked at again.
    """
    out = cache.parent.parent
    if not cache.exists():
        done = {(r["piece"], r["ahead"]) for r in earlier(out)}
        looker, results = Looker(video, clip, match, weights), []
        match.seen = known(out)
        for _ in range(8):
            new = {b for solve in players for b in breaks(solve())} - done
            for piece, ahead in sorted(new):
                if looker.seconds > 60 * minutes:
                    break
                done.add((piece, ahead))
                results.append(looker.look(piece, ahead))
                cache.write_text(json.dumps(results))
                print(f"  {len(results)}: {results[-1]}, {looker.seconds:.0f} s", flush=True)
            match.seen = known(out)
            if not new or looker.seconds > 60 * minutes:
                break
        print(f"careful look: {len(results)} moments, {looker.seconds:.0f} s, "
              f"{1000 * looker.seconds / max(1, looker.frames_done):.0f} ms per frame")
        if not cache.exists():
            cache.write_text("[]")
    match.seen = known(out)


def earlier(out: Path) -> list:
    caches = sorted((out / "appearance").glob("careful*.json"))
    return [r for cache in caches for r in json.loads(cache.read_text())]


def known(out: Path) -> set:
    """Links confirmed by any careful look so far; a piece keeps its first partner."""
    links: dict = {}
    for a, b in sorted(evidence(earlier(out))):
        if a not in links and b not in links.values():
            links[a] = b
    return set(links.items())
