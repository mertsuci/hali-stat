"""A small judge of picture cut-outs: ball or something that only looks like one.

    python ballness.py crops --sections g1,g2 --out results/mac/crops.npz
    python ballness.py train results/mac/crops.npz --check results/mac/crops-check.npz --out results/mac/ballness.pt

Nobody labels the cut-outs. While the ball is surely seen (a long stretch of
high scores), there is only one ball on the pitch, so every other candidate in
those frames is a hand, a shoe, a card, a head or a lamp.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

SIDE, WIDE = 32, 3.0  # pixels of a cut-out, its width in ball sizes
SURE, LONG = 0.6, 8  # score and number of frames of a sure stretch
HERE = Path(__file__).parent


def crop(image: np.ndarray, x: float, y: float, size: float) -> np.ndarray:
    half = max(8.0, WIDE * size / 2)
    m = np.float32([[SIDE / (2 * half), 0, SIDE / 2 - x * SIDE / (2 * half)],
                    [0, SIDE / (2 * half), SIDE / 2 - y * SIDE / (2 * half)]])
    return cv2.warpAffine(image, m, (SIDE, SIDE), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def sure_frames(path: dict, table: dict) -> set:
    """Frames in stretches where the path is seen with a high score all along."""
    def good(f):
        if f not in path or not path[f][3]:
            return False
        rows = table.get(f, np.empty((0, 4)))
        return any(np.hypot(r[0] - path[f][0], r[1] - path[f][1]) < 6 and r[3] >= SURE for r in rows)

    out, run = set(), []
    for f in sorted(path):
        if good(f):
            run = run + [f] if run and f - run[-1] == 1 else [f]
            if len(run) >= LONG:
                out.update(run)
        else:
            run = []
    return out


def pairs(path: dict, table: dict, beyond: dict) -> dict:
    """{frame: [(x, y, size, is it the ball)]}; things on the next pitch are left out, they may be balls."""
    out = {}
    for f in sure_frames(path, table):
        x, y = path[f][:2]
        rows = []
        for r, far in zip(table[f], beyond[f]):
            gap = np.hypot(r[0] - x, r[1] - y)
            if gap < 6:
                rows.append((*r[:3], 1))
            elif gap > 3 * r[2] and not far:
                rows.append((*r[:3], 0))
        out[f] = rows
    return out


def collect(folder: Path):
    import ball
    import bench

    people, balls = folder / "people", folder / "ball"
    scene, clip = ball.Scene.load(people), json.loads((people / "clip.json").read_text())
    path = ball.paths(balls, scene, {"path": ball.Rules()})["path"]
    found = pairs(path, ball.load(balls / "candidates.npz"), ball.load(balls / "beyond.npz"))
    x, y = [], []
    for n, image in bench.read_frames(str(folder / "section.mp4"), clip["first"], clip["count"]):
        for a, b, size, real in found.get(n, []):
            if n % 3 == 0 or not real:
                x.append(crop(image, a, b, size))
                y.append(real)
    return np.array(x, np.uint8).reshape(-1, SIDE, SIDE, 3), np.array(y, np.uint8)


def network():
    from torch import nn

    layers, width = [], 3
    for w in (16, 32, 64):
        layers += [nn.Conv2d(width, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2)]
        width = w
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(width, 1))


def train(x: np.ndarray, y: np.ndarray, epochs: int = 12, seed: int = 0):
    """Both kinds weigh the same; flips, brightness and blur make it less fussy."""
    import torch

    torch.manual_seed(seed)
    model = network()
    best = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
    pictures, real = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255, torch.from_numpy(y).float()
    weight = torch.where(real > 0, 0.5 / real.mean(), 0.5 / (1 - real.mean()))
    for _ in range(epochs):
        for at in torch.randperm(len(real)).split(128):
            batch = pictures[at]
            if torch.rand(1) < 0.5:
                batch = batch.flip(3)
            if torch.rand(1) < 0.3:
                batch = torch.nn.functional.avg_pool2d(batch, 3, 1, 1)
            batch = batch * (0.7 + 0.6 * torch.rand(len(at), 1, 1, 1))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(batch)[:, 0], real[at], weight[at])
            best.zero_grad()
            loss.backward()
            best.step()
    return model.eval()


def judge(model, x: np.ndarray) -> np.ndarray:
    """Chance of being the ball."""
    import torch

    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255)[:, 0]).numpy()


def look(video: str, out: Path, weights: Path = HERE / "weights" / "ballness.pt") -> dict | None:
    """{frame: chance of each candidate}, kept in `out`; None without trained networks."""
    import torch

    import ball
    import bench

    cache, nets = out / "ballness.npz", sorted(weights.parent.glob(weights.stem + "*.pt"))
    if cache.exists():
        return ball.load(cache)
    if not nets:
        return None
    models = []
    for path in nets:
        models.append(network())
        models[-1].load_state_dict(torch.load(path))
        models[-1].eval()
    clip, table, chance = json.loads((out / "clip.json").read_text()), ball.load(out / "candidates.npz"), {}
    for n, image in bench.read_frames(video, clip["first"], clip["count"]):
        if n in table:
            x = np.array([crop(image, *r[:3]) for r in table[n]], np.uint8).reshape(-1, SIDE, SIDE, 3)
            chance[n] = np.mean([judge(m, x) for m in models], 0) if len(x) else np.empty(0)
    ball.save(cache, chance)
    return chance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("crops")
    p.add_argument("--sections", required=True)
    p.add_argument("--results", default=str(HERE / "results" / "mac"))
    p.add_argument("--out", required=True)
    p = commands.add_parser("train")
    p.add_argument("crops")
    p.add_argument("--check", required=True, help="cut-outs of another section, never trained on")
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "crops":
        allowed = {s["name"] for s in json.loads((HERE / "data" / "sections.json").read_text())["development"]}
        names = args.sections.split(",")
        if not set(names) <= allowed:
            raise SystemExit(f"Only development sections: {', '.join(sorted(allowed))}")
        parts = [collect(Path(args.results) / n) for n in names]
        x, y = (np.concatenate(p) for p in zip(*parts))
        np.savez_compressed(args.out, x=x, y=y)
        print(f"{int(y.sum())} balls, {int((y == 0).sum())} other things")
        return
    import torch

    data, check = np.load(args.crops), np.load(args.check)
    model = train(data["x"], data["y"])
    chance = judge(model, check["x"])
    print(f"other section: {100 * np.mean(chance[check['y'] == 1] >= 0.5):.1f}% of balls kept, "
          f"{100 * np.mean(chance[check['y'] == 0] < 0.5):.1f}% of other things refused")
    torch.save(model.state_dict(), args.out)


if __name__ == "__main__":
    main()
