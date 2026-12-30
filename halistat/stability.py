"""Does the path depend on which moment of a player was clicked? No labels needed.

    python stability.py clip.mp4 --out results/clip [--skip ali,veli] [--skip-click 12:32]

Takes people who are clearly visible for a while, starts from several clean
moments of the same unbroken chain of pieces, and compares the paths. Two paths
that show different people at one moment cannot both be right. Paths that agree
can still be wrong together, so this is a check of steadiness, not of accuracy.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import careful
import linker
import scoring

STARTS, CLEAR, TALL = 5, 8, 70  # starts per person, clean seconds, pixels


def chains(match: linker.Match, sure: float = 0.95) -> list[list[int]]:
    """Pieces joined by links that are clear without knowing the player."""
    n = len(match.pieces)
    i, j, go, same = match.edges()
    chance, _, _ = linker.share_out(n, i, j, go + linker.LINK + same)
    after = {int(a): int(b) for a, b, c in zip(i, j, chance) if c >= sure}
    begins = set(range(n)) - set(after.values())
    out = []
    for k in sorted(begins):
        chain = [k]
        while chain[-1] in after:
            chain.append(after[chain[-1]])
        out.append(chain)
    return out


def people(match, fps: float, skip=(), most: int = 8, first: int = 0) -> list[list[int]]:
    """Chains of clearly visible people, longest first, as different as possible."""
    size = lambda c: sum(len(match.pieces[k].frames) for k in c)
    tall = lambda c: np.median([match.foot(match.pieces[k].track, match.start[k])[1] for k in c])
    good = [
        c for c in ([k for k in c if match.start[k] >= first] for c in chains(match)) if c
        and size(c) >= CLEAR * fps and tall(c) >= TALL and not set(c) & (set(skip) | match.outside)
        and len(moments(match, c)) >= 3
    ]
    chosen: list = []
    def vector(c):
        v = sum(match.pieces[k].vector * match.pieces[k].count for k in c if match.pieces[k].count)
        return v / np.linalg.norm(v)
    for c in sorted(good, key=size, reverse=True):
        together = lambda d: match.start[c[0]] <= match.end[d[-1]] and match.start[d[0]] <= match.end[c[-1]]
        if all(together(d) or vector(c) @ vector(d) < 0.5 for d in chosen):  # else maybe the same person
            chosen.append(c)
    return chosen[:most]


def moments(match, chain) -> list[int]:
    ok = [k for k in chain if match.pieces[k].count >= 2 and len(match.pieces[k].frames) >= 10]
    if len(ok) < 3:
        return []
    return [ok[x] for x in np.unique(np.linspace(0, len(ok) - 1, STARTS).round().astype(int))]


def compare(paths: list[dict]) -> dict:
    """Shares of all moments shown by at least one of two paths."""
    same = other = either = 0
    where = []
    for a, b in itertools.combinations(paths, 2):
        both = a.keys() & b.keys()
        clash = [f for f in both if a[f] != b[f]]
        either += len(a.keys() | b.keys())
        same += len(both) - len(clash)
        other += len(clash)
        where += clash
    return dict(same=100 * same / max(1, either), other=100 * other / max(1, either),
                clash=sorted(set(where)))


def spans(frames, fps: float, join: float = 1.0) -> list[tuple]:
    out: list = []
    for f in sorted(frames):
        if out and f - out[-1][1] <= join * fps:
            out[-1][1] = f
        else:
            out.append([f, f])
    return [(round(a / fps, 1), round((b + 1) / fps, 1)) for a, b in out]


def check(match, fps: float, skip=(), use=linker.Use(), first: int = 0) -> list[dict]:
    links, out = match.edges(use), []
    for chain in people(match, fps, skip, first=first):
        paths = []
        starts = moments(match, chain)
        for k in starts:
            player = linker.Player(match, use, links)
            p = match.pieces[k]
            player.tell(int(p.frames[len(p.frames) // 2]), p.track)
            player.solve()
            # Compare only from the last start on: nobody looks back before the click.
            since = match.start[starts[-1]]
            paths.append({f: t for f, t in player.shown().items() if f >= since})
        split = [f for f in set().union(*paths) if sum(f in p for p in paths) not in (0, len(paths))]
        out.append(dict(track=match.pieces[chain[0]].track, start=round(match.start[chain[0]] / fps, 1),
                        starts=len(paths), shown=[round(len(p) / fps) for p in paths],
                        silent=spans(split, fps), **compare(paths)))
        out[-1]["clash"] = spans(out[-1]["clash"], fps)
    return out


def skipped(match, out: Path, names=(), clicks=()) -> set:
    """Pieces of players used elsewhere (labels, or SECONDS:TRACK clicks)."""
    skip = set()
    at = lambda f, t: {
        k for k, p in enumerate(match.pieces) if p.track == t and p.frames[0] <= f <= p.frames[-1]
    }
    for name in filter(None, names):
        for f, point in json.loads((out / f"labels-{name}.json").read_text()).items():
            hits = scoring.tracks_at(match.tracks.get(int(f), {}), point) if point else []
            skip |= at(int(f), hits[0]) if hits else set()
    fps = json.loads((out / "clip.json").read_text())["fps"]
    for click in filter(None, clicks):
        seconds, track = click.split(":")
        player = linker.Player(match)
        player.tell(round(float(seconds) * fps), int(track))
        player.solve()
        skip |= {k for k in player.path if player.likely[k] >= linker.SHOWN}
    return skip


def show(rows: list[dict]) -> str:
    lines = ["| person (track, from s) | starts | shown s | same % | different person % | different at (s) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['track']}, {r['start']} | {r['starts']} | {r['shown']} | {r['same']:.0f} | "
                     f"{r['other']:.1f} | {r['clash'][:6]} |")
    mean = lambda k: np.mean([r[k] for r in rows])
    if rows:
        lines.append(f"\nmean: same {mean('same'):.0f}%, different person {mean('other'):.1f}%, "
                     f"shown {np.mean([np.mean(r['shown']) for r in rows]):.0f} s")
    return "\n".join(lines)


def main() -> None:
    import budget

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video")
    parser.add_argument("--out", required=True)
    parser.add_argument("--skip", default="")
    parser.add_argument("--since", type=float, default=0, help="seconds; only people from then on")
    parser.add_argument("--skip-click", default="")
    args = parser.parse_args()
    out = Path(args.out)
    match = budget.build(args.video, out)
    match.seen = careful.known(out)
    fps = json.loads((out / "clip.json").read_text())["fps"]
    skip = skipped(match, out, args.skip.split(","), args.skip_click.split(","))
    report = show(check(match, fps, skip, first=round(args.since * fps)))
    (out / "stability.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
