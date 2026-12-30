"""Compare the plain follower with the colour-checking one on saved tracks.

    python evaluate.py clip.mp4 --out results/clip --player ali --tune
    python evaluate.py clip.mp4 --out results/clip --player ali
    python evaluate.py clip.mp4 --out results/clip --player ali --rejoin

Features are computed once per combo and cached in OUT/colour/ and
OUT/appearance/. `--rejoin` compares the colour follower with the one that finds
a returning player itself, and lists every question over the whole clip.
`--tune` picks settings on the first half only and saves them; the plain run
reports both halves with those settings.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

import appearance
import bench
import follower
import rejoin
import scoring

PRIMARY = "rfdetr-medium@1+bytetrack"
CHECKS = "rfdetr-large@1+bytetrack,yolox-m@1+ocsort"
WINDOW = 30  # seconds simulated from each start


def load_looks(video: str, out: Path, combo: str, clip: dict, tracks: dict) -> dict:
    cache = out / "colour" / f"{combo}.npz"
    if not cache.exists():
        with np.load(out / f"{combo.split('+')[0]}.npz") as data:
            dets = {int(k): data[k] for k in data.files}
        first, count = clip["first"], clip["count"]
        sample = [
            (n, image)
            for n, image in bench.read_frames(video, first, count)
            if (n - first) % 150 == 0
        ]
        grass = follower.grass_colours(
            [image for _, image in sample],
            [dets[n][dets[n][:, 4] >= 0.3, :4] for n, _ in sample],
        )
        keys, hists, hidden = [], [], []
        for number, image in bench.read_frames(video, first, count):
            boxes = tracks.get(number, {})
            found = dets[number][dets[number][:, 4] >= 0.3, :4]
            everyone = np.concatenate([np.array(list(boxes.values())).reshape(-1, 4), found])
            for track, box in boxes.items():
                keys.append((number, track))
                hists.append(follower.describe(image, box, grass))
                hidden.append(follower.covered(box, everyone))
        cache.parent.mkdir(exist_ok=True)
        np.savez_compressed(cache, keys=keys, hists=hists, hidden=hidden)
    looks: dict = {}
    with np.load(cache) as data:
        for (frame, track), hist, share in zip(data["keys"], data["hists"], data["hidden"]):
            looks.setdefault(int(frame), {})[int(track)] = (hist, float(share))
    return looks


def load_pieces(video: str, out: Path, combo: str, clip: dict, tracks, looks, overlap):
    with np.load(out / f"{combo.split('+')[0]}.npz") as data:
        dets = {int(k): data[k] for k in data.files}
    cache = out / "appearance" / f"{combo}.npz"
    return rejoin.Pieces(appearance.extract(video, clip, tracks, dets, cache), looks, overlap)


def questions(tracks, labels, make, fps) -> list[str]:
    """Play the whole clip once and describe each question the user would get."""
    real, lines = make(), []

    class Logged:
        def __call__(self, frame, track):
            lines.append(f"{frame / fps:6.1f}s user clicks track {track}")
            return self.note(real(frame, track))

        def note(self, answer):
            path, end = answer
            if end < max(tracks):
                lines.append(f"{(end + 1) / fps:6.1f}s asks (last shown track {path[max(path)]})")
            return answer

    logged = Logged()
    if hasattr(real, "decline"):
        Logged.asked = property(lambda self: real.asked)
        def decline(frame):
            lines.append(f"{frame / fps:6.1f}s user says no")
            return logged.note(real.decline(frame))
        logged.decline = decline
    score = scoring.score_player(tracks, labels, logged)
    lines += [f"       {frame / fps:.1f}s {what} track {t}" for frame, what, t in getattr(real, "log", [])]
    if hasattr(real, "filled"):
        lines.append("filled right/wrong: {}/{}".format(*filled(tracks, labels, [real])))
    return lines + [str(score)]


def filled(tracks, labels, followers, length=None) -> tuple[int, int]:
    """Labelled moments that gap filling got right and wrong."""
    right = wrong = 0
    for f in followers:
        for frame, track in f.filled.items():
            if frame in labels and (length is None or frame < f.begin + length):
                hit = labels[frame] and track in scoring.tracks_at(tracks[frame], labels[frame])
                right, wrong = right + bool(hit), wrong + (not hit)
    return right, wrong


def measure(tracks, looks, labels, settings, first, last, length, pieces=None, offline=True) -> dict:
    """`settings=None` measures the plain follower, `pieces` the rejoining one."""
    made: list = []
    if pieces is not None:
        def make():
            made.append(rejoin.Rejoiner(tracks, looks, settings, pieces, offline=offline))
            return made[-1]
    elif settings is None:
        make = lambda: scoring.follow_track(tracks)
    else:
        make = lambda: follower.Follower(tracks, looks, settings).follow
    result = scoring.score_windows(tracks, labels, make, first, last, length)
    result["filled"] = filled(tracks, labels, made, length)
    return result


def pick(results: list, base: dict) -> tuple:
    """Lowest wrong share among settings that do not just ask or drop more."""
    allowed = [
        r for r in results
        if r[1]["followed_pct"] >= base["followed_pct"] - 10
        and r[1]["asks_per_window"] <= base["asks_per_window"] + 2 * WINDOW / 60
    ]
    if not allowed:
        raise SystemExit("No setting stays within the allowed questions and coverage.")
    return min(allowed, key=lambda r: (r[1]["wrong_pct"], -r[1]["followed_pct"]))


def show(name: str, r: dict) -> str:
    return (
        f"| {name} | {r['wrong_pct']:.1f} ({r['wrong_p10']:.0f}-{r['wrong_p90']:.0f}) "
        f"| {r['asks_per_window'] * 60 / WINDOW:.1f} | {r['followed_pct']:.1f} | {r['starts']} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video")
    parser.add_argument("--out", required=True)
    parser.add_argument("--player", required=True)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--rejoin", action="store_true")
    parser.add_argument("--combos", default=f"{PRIMARY},{CHECKS}")
    args = parser.parse_args()

    out = Path(args.out)
    clip = json.loads((out / "clip.json").read_text())
    path = out / f"labels-{args.player}.json"
    labels = {int(k): v for k, v in json.loads(path.read_text()).items()}
    first, end = clip["first"], clip["first"] + clip["count"]
    half, length = first + clip["count"] // 2, round(WINDOW * clip["fps"])
    chosen = out / "follower.json"

    if args.tune:
        tracks = scoring.load_tracks(out / f"{PRIMARY}.csv")
        looks = load_looks(args.video, out, PRIMARY, clip, tracks)
        early = {f: p for f, p in labels.items() if f < half}
        base = measure(tracks, looks, early, None, first, half, length)
        grid = itertools.product(
            (0.45, 0.55, 0.65, 0.75), (0.05, 0.12), (0.0, 0.05), (0.15, 0.35), (5, 15)
        )
        results = []
        for keep, margin, ambiguity, overlap, settle in grid:
            s = follower.Settings(keep, margin, ambiguity, overlap, settle)
            results.append((s, measure(tracks, looks, early, s, first, half, length)))
        best, score = pick(results, base)
        chosen.write_text(json.dumps(asdict(best), indent=2))
        print(best, show("first half, plain", base), show("first half, colour", score), sep="\n")
        return

    settings = follower.Settings(**json.loads(chosen.read_text()))
    if args.rejoin:
        tracks = scoring.load_tracks(out / f"{PRIMARY}.csv")
        looks = load_looks(args.video, out, PRIMARY, clip, tracks)
        pieces = load_pieces(args.video, out, PRIMARY, clip, tracks, looks, settings.overlap)
        lines = [
            "| half, follower | wrong % (p10-p90) | questions/min | followed % | starts | filled right/wrong |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for part, a, b in (("first 90 s", first, half), ("second 90 s", half, end)):
            inside = {f: p for f, p in labels.items() if a <= f < b}
            for name, p in (("colour", None), ("rejoin", pieces), ("offline", pieces)):
                r = measure(tracks, looks, inside, settings, a, b, length, p, name == "offline")
                lines.append(show(f"{part}, {name}", r) + " {}/{} |".format(*r["filled"]))
        for name, make in (
            ("colour", lambda: follower.Follower(tracks, looks, settings).follow),
            ("rejoin", lambda: rejoin.Rejoiner(tracks, looks, settings, pieces, offline=False)),
            ("offline", lambda: rejoin.Rejoiner(tracks, looks, settings, pieces)),
        ):
            lines += ["", f"Whole clip, {name}:", ""]
            lines += [f"    {line}" for line in questions(tracks, labels, make, clip["fps"])]
        report = "\n".join(lines) + "\n"
        (out / f"rejoin-scores-{args.player}.md").write_text(report)
        print(report)
        return

    lines = [
        "| combo, half, follower | wrong % (p10-p90) | questions/min | followed % | starts |",
        "| --- | --- | --- | --- | --- |",
    ]
    for combo in args.combos.split(","):
        tracks = scoring.load_tracks(out / f"{combo}.csv")
        looks = load_looks(args.video, out, combo, clip, tracks)
        for part, a, b in (("first 90 s", first, half), ("second 90 s", half, end)):
            inside = {f: p for f, p in labels.items() if a <= f < b}
            for name, s in (("plain", None), ("colour", settings)):
                r = measure(tracks, looks, inside, s, a, b, length)
                lines.append(show(f"{combo}, {part}, {name}", r))
    report = "\n".join(lines) + "\n"
    (out / "follower-scores.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
