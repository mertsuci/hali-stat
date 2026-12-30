"""How right is the followed path after 0, 1, 3, ... well chosen questions?

    python budget.py clip.mp4 --out results/clip --players ali,veli [--ablation]
        [--careful weights/sam2.1_hiera_small.pt]

The user clicks once at the start. Then the linker asks about the stretch it
doubts most, the label answers, and the whole path is solved again.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import evaluate
import linker
import look
import pitch
import scoring

BUDGETS = (0, 1, 3, 5, 10, 20)


def build(video: str, out: Path, combo: str = evaluate.PRIMARY) -> linker.Match:
    clip = json.loads((out / "clip.json").read_text())
    tracks = scoring.load_tracks(out / f"{combo}.csv")
    looks = evaluate.load_looks(video, out, combo, clip, tracks)
    overlap = json.loads((out / "follower.json").read_text())["overlap"]
    evaluate.load_pieces(video, out, combo, clip, tracks, looks, overlap)  # fills the cache
    with np.load(out / "appearance" / f"{combo}.npz") as data:
        samples = {k: data[k] for k in data.files}
    rows, deep = look.careful_look(
        video, clip, tracks, samples, out / "appearance" / f"{combo}-look.npz"
    )
    frame, track = samples["frame"][rows], samples["track"][rows]
    pieces = linker.cut(tracks, looks, overlap)
    owner = np.full(len(rows), -1)
    for k, p in enumerate(pieces):
        owner[(track == p.track) & (frame >= p.frames[0]) & (frame <= p.frames[-1])] = k
    x = look.inputs(deep, samples["parts"][rows])
    plane, unsure = linker.camera(video, clip, tracks, out / "appearance" / "camera-v2.npy")
    match = linker.Match(tracks, pieces, plane, clip["first"], unsure=unsure)
    votes = pitch.votes(video, clip, tracks, out / "appearance" / "pitch.npy")
    match.outside = pitch.outside(pieces, votes)
    # Learn on half the pieces and calibrate on the other half, then learn on all.
    half = {k for k in range(len(pieces)) if k % 2}
    linker.calibrate(match, look.learn(x, frame, owner, half), frame, owner,
                     [k for k in range(len(pieces)) if k % 2 == 0])
    vectors = look.learn(x, frame, owner)
    for k, p in enumerate(pieces):
        mine = vectors[owner == k]
        if len(mine):
            p.vector, p.count = mine.mean(0), len(mine)
    changed = [
        match.alike(a.vector, a.count, k) < -1
        for a, k in match.crossings() if a.vector is not None and pieces[k].vector is not None
    ]
    match.swap = float(np.clip(np.mean(changed), 0.02, 0.4)) if changed else match.swap
    return match


def grade(shown: dict, tracks: dict, labels: dict, since: int) -> dict:
    count = dict(visible=0, followed=0, wrong=0)
    errors = []
    for frame, point in labels.items():
        if frame < since:
            continue
        hits = scoring.tracks_at(tracks.get(frame, {}), point) if point else []
        track = shown.get(frame)
        count["visible"] += point is not None
        count["followed"] += track is not None and track in hits
        count["wrong"] += track is not None and track not in hits
        if track is not None and track not in hits or track is None and point:
            errors.append((frame, track, hits))
    seen = max(1, count["followed"] + count["wrong"])
    return dict(
        wrong=100 * count["wrong"] / seen,
        followed=100 * count["followed"] / max(1, count["visible"]),
        errors=errors,
    )


def play(match, labels: dict, use=linker.Use(), links=None, most: int = max(BUDGETS)):
    """Ask up to `most` questions; return the grade after each and the player."""
    labels = dict(sorted(labels.items()))
    since, track = next(
        (f, h[0]) for f, p in labels.items()
        if p and (h := scoring.tracks_at(match.tracks.get(f, {}), p))
    )
    player = linker.Player(match, use, links)
    if not player.tell(since, track):
        raise SystemExit("The first click is inside a crowd; label a clearer start.")
    frames = [f for f in labels if f > since]
    asked, grades, questions = set(), [], []
    while True:
        player.solve()
        grades.append(grade(player.shown(), match.tracks, labels, since))
        ask = player.next_question(frames, asked) if len(questions) < most else None
        if ask is None:
            break
        asked.add(ask)
        hits = scoring.tracks_at(match.tracks.get(ask, {}), labels[ask]) if labels[ask] else []
        if labels[ask] is None:
            player.tell(ask, None)
        elif hits:
            player.tell(ask, hits[0])
        questions.append(ask)
    return grades, questions, player


def hard(player, frames, fps: float) -> list[tuple]:
    """Stretches in which the path is in doubt: (start s, end s, boxes involved)."""
    m, doubt, out, run = player.m, player.doubt(frames), [], []
    for x in range(len(frames) + 1):
        if x < len(frames) and doubt[x] > 0.2:
            run.append(frames[x])
        elif run:
            inside = (m.start <= run[-1]) & (m.end >= run[0]) & (player.likely > 0.05)
            who = {m.pieces[k].track for k in np.flatnonzero(inside)}
            out.append((run[0] / fps, (run[-1] + 1) / fps, len(who)))
            run = []
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video")
    parser.add_argument("--out", required=True)
    parser.add_argument("--players", required=True)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--careful", help="SAM 2.1 small weights, for the hard moments")
    args = parser.parse_args()
    out, began = Path(args.out), time.time()
    match = build(args.video, out)
    print(f"{len(match.pieces)} pieces, spread {np.round(match.spread[1], 2)}, "
          f"odds {np.round(match.odds, 1)}, swap {match.swap:.2f}, {time.time() - began:.0f} s")
    fps = json.loads((out / "clip.json").read_text())["fps"]
    names = args.players.split(",")
    everyone = {
        n: {int(k): v for k, v in json.loads((out / f"labels-{n}.json").read_text()).items()}
        for n in names
    }
    ways = {"linker": linker.Use()}
    if args.ablation:
        ways |= {
            "no continuity": linker.Use(continuity=False),
            "no appearance": linker.Use(appearance=False),
            "no elimination": linker.Use(elimination=False),
        }
    lines = ["| player, way | " + " | ".join(f"{b} questions" for b in BUDGETS) + " |",
             "| --- |" + " --- |" * len(BUDGETS)]
    if args.careful:
        ways["linker + careful look"] = linker.Use()
    notes = []
    for way, use in ways.items():
        if "careful" in way:
            import careful

            solve = [
                lambda labels=labels, most=most: play(match, labels, most=most)[2]
                for labels in everyone.values() for most in (0, 3)
            ]
            clip = json.loads((out / "clip.json").read_text())
            careful.run(args.video, clip, match, Path(args.careful), solve,
                        out / "appearance" / "careful.json")
        links = match.edges(use)
        for name, labels in everyone.items():
            grades, questions, player = play(match, labels, use, links)
            row = [grades[min(b, len(grades) - 1)] for b in BUDGETS]
            cells = [f"{g['wrong']:.1f} / {g['followed']:.1f}" for g in row]
            lines.append(f"| {name}, {way} | " + " | ".join(cells) + " |")
            if way.startswith("linker"):
                notes.append(f"{name}, {way}, asked at (s): {[round(q / fps) for q in questions]}")
                for b in (0, 3, 10):
                    g = grades[min(b, len(grades) - 1)]
                    notes.append(f"  errors after {b}: " + ", ".join(
                        f"{f / fps:.0f}s {t or 'lost'}{'->' + str(h) if t else ''}"
                        for f, t, h in g["errors"]))
                once, _, start = play(match, labels, use, links, most=0)
                parts = hard(start, sorted(range(min(labels), max(labels) + 1)), fps)
                notes.append(f"  in doubt after one click: {sum(b - a for a, b, _ in parts):.0f} s: "
                             + ", ".join(f"{a:.1f}-{b:.1f} ({n})" for a, b, n in parts))
    report = "wrong % / followed %, whole clip\n\n" + "\n".join(lines + [""] + notes) + "\n"
    name = "ablation" if args.ablation else "budget"
    (out / f"{name}-scores.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
