"""When does the referee whistle? A small network trained on made-up whistles.

    python whistle.py train match.mp4 --parts g1,g2,g3 --out weights/whistle.pt
    python whistle.py find  clip.mp4 --out results/top-tam/whistle.json

Real whistles are few, so whistles of many kinds are drawn, given an echo and
laid over real sound of the match (commentator, shouting, noise), next to the
few real ones of data/whistles.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RATE, STEP, SIZE = 16000, 256, 1024
LOW, HIGH = 1800, 5600  # Hz
LONG = 32  # steps in one look, half a second
HERE = Path(__file__).parent


def sound(video: str, start: float = 0, end: float = 1e9) -> np.ndarray:
    import av

    parts = []
    with av.open(video) as source:
        stream = source.streams.audio[0]
        change = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        source.seek(int(start * 1e6))
        for frame in source.decode(stream):
            if frame.time >= end:
                break
            if frame.time + frame.samples / frame.sample_rate > start:
                parts += [f.to_ndarray().ravel() for f in change.resample(frame)]
    x = np.concatenate(parts).astype(np.float32)
    return x + np.random.default_rng(0).normal(0, 1e-3, len(x)).astype(np.float32)  # silence has no usual level


def loudness(windows: np.ndarray) -> np.ndarray:
    hz = np.fft.rfftfreq(SIZE, 1 / RATE)
    return 20 * np.log10(np.abs(np.fft.rfft(windows * np.hanning(SIZE), axis=1))[:, (hz >= LOW) & (hz <= HIGH)] + 1e-3)


def picture(x: np.ndarray) -> np.ndarray:
    """Loudness by time and pitch, each pitch against its usual level."""
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, SIZE // 2), SIZE)[::STEP]
    return ((loudness(windows) - levels(x)) / 20).astype(np.float32)


def whistle(rng) -> np.ndarray:
    """A made-up whistle: two or three close tones, a trill, an echo."""
    n = int(rng.uniform(0.12, 0.9) * RATE)
    t = np.arange(n) / RATE
    base, trill = rng.uniform(2200, 4300), rng.uniform(15, 60)
    bend = rng.uniform(-30, 30) * t / t[-1] + rng.uniform(0, 20) * np.sin(2 * np.pi * trill * t)
    x = np.zeros(n)
    for k in range(rng.integers(1, 4)):
        tone = base + k * rng.uniform(180, 420) + bend
        x += rng.uniform(0.4, 1) * np.sin(2 * np.pi * np.cumsum(tone) / RATE + rng.uniform(0, 6))
    x *= 1 - rng.uniform(0, 0.6) * (0.5 + 0.5 * np.sin(2 * np.pi * trill * t))
    x *= np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
    tail = int(rng.uniform(0.1, 0.5) * RATE)
    echo = rng.normal(size=tail) * np.exp(-np.arange(tail) / (tail / 5))
    size = 2 ** int(np.ceil(np.log2(n + tail)))
    wet = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(echo, size))[: n + tail]
    x = np.pad(x, (0, tail)) + rng.uniform(0.1, 0.6) * wet / (np.abs(wet).max() + 1e-9)
    return (x / np.abs(x).max()).astype(np.float32)


def network():
    from torch import nn

    layers, width = [], 1
    for w in (12, 24, 48):
        layers += [nn.Conv2d(width, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2)]
        width = w
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d((1, 8)), nn.Flatten(), nn.Dropout(0.3), nn.Linear(width * 8, 1))


def levels(x: np.ndarray) -> np.ndarray:
    """Usual loudness of every pitch in a recording."""
    return np.median(loudness(np.lib.stride_tricks.sliding_window_view(x, SIZE)[::4000]), 0)


def examples(parts: list, count: int, rng, hard: list = ()) -> tuple:
    """Half a second each: match sound as it is, or with a whistle in it.

    `parts` are (sound, seconds of its real whistles). Half of the whistles are
    made up; the others are the real ones, louder or softer, laid over another place.
    `hard` are (part, second) of sounds once taken for a whistle; they come more often.
    """
    usual = [levels(x) for x, _ in parts]
    real = [x[int((t - 0.5) * RATE) : int((t + 0.8) * RATE)] for x, times in parts for t in times if t > 0.5]
    span, x, y = LONG * STEP, [], []
    while len(y) < count:
        k = int(rng.integers(len(parts)))
        sound_, times = parts[k]
        at = int(rng.integers(SIZE, len(sound_) - span - SIZE))
        if len(y) % 2 == 0 and hard and rng.random() < 0.6:
            k, begins = hard[int(rng.integers(len(hard)))]
            sound_, times = parts[k]
            at = int(np.clip((begins + rng.uniform(-0.1, 0.1)) * RATE, SIZE, len(sound_) - span - SIZE))
        if any(abs((at + span / 2) / RATE - t) < 0.9 for t in times):
            continue
        piece = sound_[at : at + span + SIZE].copy()
        yes = len(y) % 2
        if yes and real and rng.random() < 0.5:
            w = real[int(rng.integers(len(real)))]
            shift = int((0.5 + rng.uniform(-0.35, 0.1)) * RATE)  # the whistle begins at 0.5 s or a little before
            piece = 10 ** rng.uniform(-0.4, 0.2) * w[shift - SIZE // 2 :][: len(piece)] + rng.uniform(0, 0.7) * piece
        elif yes:
            level = np.median(np.abs(sound_)) + 1e-6
            w = whistle(rng) * level * 10 ** rng.uniform(0.0, 1.5)
            begin = int(rng.integers(0, span // 2))
            end = min(len(piece), begin + len(w))
            piece[begin:end] += w[: end - begin]
        windows = np.lib.stride_tricks.sliding_window_view(piece, SIZE)[::STEP][:LONG]
        x.append((loudness(windows) - usual[k]) / 20)
        y.append(yes)
    return np.array(x, np.float32), np.array(y, np.float32)


def train(parts: list, count: int = 3000, epochs: int = 6, seed: int = 0):
    """Two rounds: the second one with the sounds the first took for a whistle."""
    import torch

    torch.manual_seed(seed)
    rng, model, hard = np.random.default_rng(seed), network(), []
    for rate in (2e-3, 1e-3):
        x, y = (torch.from_numpy(a) for a in examples(parts, count, rng, hard))
        best = torch.optim.AdamW(model.train().parameters(), rate, weight_decay=1e-2)
        calm = torch.optim.lr_scheduler.CosineAnnealingLR(best, epochs)
        for _ in range(epochs):
            for at in torch.randperm(len(y)).split(64):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[at][:, None])[:, 0], y[at])
                best.zero_grad()
                loss.backward()
                best.step()
            calm.step()
        model.eval()
        for k, (sound_, times) in enumerate(parts):
            t, chance = hear(model, sound_)
            hard += [(k, a) for a, c in zip(t, chance) if c > 0.3 and all(abs(a + 0.25 - r) > 0.9 for r in times)]
    return model


def hear(model, x: np.ndarray, every: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """(seconds, chance of a whistle) for half seconds that overlap."""
    import torch

    image = picture(x)
    starts = np.arange(0, len(image) - LONG, every)
    chance = []
    with torch.no_grad():
        for part in np.array_split(starts, max(1, len(starts) // 512)):
            batch = torch.from_numpy(np.stack([image[k : k + LONG] for k in part]))[:, None]
            chance.append(torch.sigmoid(model(batch)[:, 0]).numpy())
    return starts * STEP / RATE, np.concatenate(chance)


def calls(times: np.ndarray, chance: np.ndarray, sure: float = 0.9) -> list[dict]:
    """Whistles as [first second it may have begun, chance]."""
    out = []
    for t, c in zip(times, chance):
        if c < sure:
            continue
        if out and t - out[-1]["last"] <= 0.4:
            out[-1]["last"] = float(t)
            out[-1]["chance"] = max(out[-1]["chance"], float(c))
        else:
            out.append(dict(first=float(t), last=float(t), chance=float(c)))
    # A look is half a second long; what is in all of the looks lies in the middle.
    return [dict(time=round((o["first"] + o["last"]) / 2 + 0.25, 2), chance=round(o["chance"], 3),
                 looks=round((o["last"] - o["first"]) / (4 * STEP / RATE)) + 1) for o in out]


def listen(x: np.ndarray, weights: Path = HERE / "weights" / "whistle.pt", sure: float = 0.8) -> list[dict]:
    """Whistles in a recording, by the mean of all networks trained with other seeds."""
    import torch

    heard = []
    for path in sorted(weights.parent.glob(weights.stem + "*.pt")):
        model = network()
        model.load_state_dict(torch.load(path))
        heard.append(hear(model.eval(), x))
    return calls(heard[0][0], np.mean([c for _, c in heard], 0), sure)


def shouting(x: np.ndarray, fps: float, count: int) -> np.ndarray:
    """Per picture the share of the recording that is quieter in the range of a voice (3 s averages)."""
    half = RATE // 2
    pieces = x[: len(x) // half * half].reshape(-1, half) * np.hanning(half)
    hz = np.fft.rfftfreq(half, 1 / RATE)
    power = (np.abs(np.fft.rfft(pieces, axis=1))[:, (hz > 300) & (hz < 3500)] ** 2).sum(1)
    loud = np.convolve(10 * np.log10(power + 1e-9), np.ones(6) / 6, "same")
    rank = np.searchsorted(np.sort(loud), loud) / len(loud)
    return rank[np.minimum((np.arange(count) / fps * 2).astype(int), len(rank) - 1)]


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["train", "find"])
    parser.add_argument("video")
    parser.add_argument("--parts", default="clip,g1,g2,g3", help="development sections whose sound is the background")
    parser.add_argument("--weights", default=str(HERE / "weights" / "whistle.pt"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "train":
        table = {s["name"]: s for s in json.loads((HERE / "data" / "sections.json").read_text())["development"]}
        table["clip"] = dict(name="clip", start=2054.44, end=2279.7)  # the short clip inside the match
        parts = [table[n] for n in args.parts.split(",")]  # a test section is not in the table
        real = json.loads((HERE / "data" / "whistles.json").read_text())
        model = train([(sound(args.video, s["start"], s["end"]), real[s["name"]]) for s in parts], seed=args.seed)
        torch.save(model.state_dict(), args.out)
        return
    found = listen(sound(args.video), Path(args.weights))
    Path(args.out).write_text(json.dumps(found, indent=1))
    print(len(found), "whistles")


if __name__ == "__main__":
    main()
