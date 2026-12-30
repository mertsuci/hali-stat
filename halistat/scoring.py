"""Identity scoring for one hand-labelled player.

Labels map a frame number to the player's [x, y], or to None when the player is
out of view. Scoring simulates the product: the user clicks themselves once, the
system follows that track, and the user clicks again only when the track ends.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

MARGIN = 0.15  # a click may land slightly outside the box

Tracks = dict[int, dict[int, tuple[float, float, float, float]]]


def load_tracks(path: Path) -> Tracks:
    tracks: Tracks = defaultdict(dict)
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            box = tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2"))
            tracks[int(row["frame"])][int(row["track"])] = box
    return dict(tracks)


def tracks_at(boxes: dict, point) -> list[int]:
    """Track ids whose box covers the point, best centred first."""
    hits = []
    for track, (x1, y1, x2, y2) in boxes.items():
        dx = abs(point[0] - (x1 + x2) / 2) / max(x2 - x1, 1)
        dy = abs(point[1] - (y1 + y2) / 2) / max(y2 - y1, 1)
        if max(dx, dy) <= 0.5 + MARGIN:
            hits.append((max(dx, dy), track))
    return [track for _, track in sorted(hits)]


def follow_track(tracks: Tracks):
    """The plain follower: stay on the clicked id until that track ends."""
    last_seen: dict[int, int] = {}
    for frame, boxes in tracks.items():
        for track in boxes:
            last_seen[track] = max(frame, last_seen.get(track, frame))

    def follow(start: int, track: int):
        return dict.fromkeys(range(start, last_seen[track] + 1), track), last_seen[track]

    return follow


def score_player(tracks: Tracks, labels: dict, follow=None) -> dict:
    """`follow(frame, track)` returns ({frame: track shown}, last frame before asking).

    A follower that names somebody (`asked`) and has `decline(frame)` keeps searching after a "no", which counts as
    a click. Time it spends searching silently counts as not followed.
    """
    follow = follow or follow_track(tracks)
    counts = dict(labels=len(labels), visible=0, found=0, followed=0, wrong=0, clicks=0, mixups=0)
    path, end, was_wrong = {}, None, False
    for frame in sorted(labels):
        point, boxes = labels[frame], tracks.get(frame, {})
        hits = tracks_at(boxes, point) if point else []
        counts["visible"] += point is not None
        counts["found"] += bool(hits)

        if end is not None and end < frame:
            if hits or getattr(follow, "asked", None) is None:
                end = None  # the follower gave up, so the user is asked again
            else:  # "is this you?" while the player is not there: the user says no
                counts["clicks"] += 1
                path, end = follow.decline(frame)
        if end is None and hits:
            (path, end), was_wrong = follow(frame, hits[0]), False
            counts["clicks"] += 1
        following = path.get(frame) if end is not None else None
        if following is None or following not in boxes:
            continue
        wrong = following not in hits  # on somebody else, or player out of view
        counts["followed"] += not wrong
        counts["wrong"] += wrong
        counts["mixups"] += wrong and not was_wrong
        was_wrong = wrong
    return counts


def score_windows(tracks: Tracks, labels: dict, make_follow, first: int, last: int, length: int):
    """Start from every labelled sighting in [first, last - length] and average.

    `make_follow()` gives a fresh follower for each start, so nothing learned in
    one window leaks into another. Returns pooled rates and their spread.
    """
    starts = [
        f for f in sorted(labels)
        if first <= f <= last - length and labels[f] and tracks_at(tracks.get(f, {}), labels[f])
    ]
    if not starts:
        raise ValueError("No labelled sighting to start from in this range.")
    parts = []
    for start in starts:
        window = {f: p for f, p in labels.items() if start <= f < start + length}
        parts.append(score_player(tracks, window, make_follow()))
    total = {key: sum(part[key] for part in parts) for key in parts[0]}
    each = sorted(100 * p["wrong"] / max(1, p["wrong"] + p["followed"]) for p in parts)
    return {
        "starts": len(starts),
        "wrong_pct": 100 * total["wrong"] / max(1, total["wrong"] + total["followed"]),
        "wrong_p10": each[round(0.1 * (len(each) - 1))],
        "wrong_p90": each[round(0.9 * (len(each) - 1))],
        "followed_pct": 100 * total["followed"] / max(1, total["visible"]),
        "asks_per_window": (total["clicks"] - len(parts)) / len(parts),
    }


def combine(parts: list[dict]) -> dict:
    total = {key: sum(part[key] for part in parts) for key in parts[0]}
    shown = total["followed"] + total["wrong"]
    visible = max(1, total["visible"])
    return {
        "wrong_pct": round(100 * total["wrong"] / max(1, shown), 1),
        "mixups": total["mixups"],
        "clicks": total["clicks"],
        "followed_pct": round(100 * total["followed"] / visible, 1),
        "found_pct": round(100 * total["found"] / visible, 1),
    }
