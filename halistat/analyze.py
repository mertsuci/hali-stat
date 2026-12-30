"""Video in, players out: detect, track, link every track piece, cut one path per player.

    python halistat/analyze.py clip.mp4 --out app_data/clip

Writes match.json (and thumbnails) next to the cached detections.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))

import cv2
import numpy as np

import bench
import budget
import evaluate
import linker
import stability

COMBO = evaluate.PRIMARY
FOLLOWER = dict(keep=0.45, margin=0.05, ambiguity=0.0, overlap=0.35, settle=15, reach=1.5)
MOST, SHORTEST = 12, 5.0  # players listed, seconds a player must be placed
EVERY = 2  # frames between stored boxes; the page interpolates


def step(text: str) -> None:
    print(f"STEP {text}", flush=True)


def detect(video: str, out: Path) -> dict:
    capture, fps = bench.open_video(video)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    detector, tracker = COMBO.split("+")
    name, tiles = detector.split("@")
    bench.run(SimpleNamespace(video=video, out=str(out), start=0, seconds=count / fps,
                              detectors=name, tiles=tiles, trackers=tracker, high=0.5))
    (out / "follower.json").write_text(json.dumps(FOLLOWER))
    return json.loads((out / "clip.json").read_text())


def players(match: linker.Match, fps: float) -> list[dict]:
    """One solved path for every person seen long enough, longest first."""
    chains = [c for c in stability.chains(match) if not set(c) & match.outside]
    size = lambda c: sum(len(match.pieces[k].frames) for k in c)
    found: list[dict] = []
    for chain in sorted(chains, key=size, reverse=True):
        if size(chain) < SHORTEST * fps or len(found) == MOST:
            break
        piece = match.pieces[max(chain, key=lambda k: len(match.pieces[k].frames))]
        frame = int(sorted(piece.frames)[len(piece.frames) // 2])
        player = linker.Player(match)
        if not player.tell(frame, piece.track):
            continue
        player.solve()
        path = {int(f): int(t) for f, t in player.shown().items()}
        # The same person reached from another chain: skip.
        if any(sum(o.get(f) == t for f, t in path.items()) > 0.5 * len(path)
               for o in (p["path"] for p in found)):
            continue
        if len(path) >= SHORTEST * fps:
            found.append(dict(path=path))
    return found


def thumbnail(video: str, frame: int, box, to: Path) -> None:
    for _, image in bench.read_frames(video, frame, 1):
        x1, y1, x2, y2 = (max(0, int(v)) for v in box)
        cv2.imwrite(str(to), cv2.resize(image[y1:y2, x1:x2], (90, 180), interpolation=cv2.INTER_CUBIC))


def describe(video: str, clip: dict, tracks: dict, found: list[dict], out: Path, names=None) -> dict:
    """match.json: what the web page needs to draw players and cut their moments."""
    capture, fps = bench.open_video(video)
    wide, high = int(capture.get(3)), int(capture.get(4))
    listed = []
    for i, entry in enumerate(found):
        boxes = {f: tracks[f][t] for f, t in entry["path"].items()}
        best = max(boxes, key=lambda f: (not linker.at_edge(boxes[f], 8), boxes[f][3] - boxes[f][1]))
        (out / "thumbs").mkdir(exist_ok=True)
        thumbnail(video, best, boxes[best], out / "thumbs" / f"{i}.jpg")
        listed.append(dict(
            id=i, name=(names or {}).get(i, f"Oyuncu {i + 1}"), seconds=round(len(boxes) / fps, 1),
            boxes=[[f, *(round(float(v)) for v in boxes[f])] for f in sorted(boxes) if f % EVERY == 0],
        ))
    return dict(fps=fps, width=wide, height=high, frames=clip["count"], players=listed, stats=None)


def analyze(video: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    step("Oyuncular aranıyor")
    clip = detect(video, out)
    step("Parçalar birleştiriliyor")
    match = budget.build(video, out)
    step("Oyuncu yolları çıkarılıyor")
    data = describe(video, clip, match.tracks, players(match, clip["fps"]), out)
    (out / "match.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    step("Hazır")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    analyze(args.video, Path(args.out))


if __name__ == "__main__":
    main()
