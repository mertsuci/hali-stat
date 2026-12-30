"""Find the clicked player again instead of asking.

`follower.Follower` watches one track. When it loses the player or doubts, this
waits silently, collects about a second of head-to-shoes colour evidence on each
visible track, and then continues alone if one of them clearly matches. It asks
only when somebody plausible is there but stays unclear.

The video is recorded, so it may look both ways: a click also teaches from the
clean moments before it, and a gap is filled in once the player is found again.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

import appearance
import follower

BREAK = 30  # frames unseen after which a track may have become somebody else


@dataclass(frozen=True)
class Rules:
    """Chosen on the other players with selfcheck.py, not on the labelled one."""

    keep: float = 0.40  # largest distance accepted without asking
    margin: float = 0.06  # how much worse the second best explanation must be
    plausible: float = 0.45  # beyond this it is somebody else
    evidence: int = 6  # samples before accepting, about one second
    patience: int = 12  # samples before asking
    most: int = 24  # newest samples used per candidate
    short: int = 3  # samples a stretch inside a gap needs to count for or against


class Pieces:
    """Samples grouped into stretches in which a track cannot have swapped people."""

    def __init__(self, samples: dict, looks: dict, overlap: float):
        self.frame, self.track = samples["frame"], samples["track"]
        self.parts, self.height = samples["parts"], samples["height"]
        hidden = defaultdict(list)
        for frame in sorted(looks):
            for track, (_, share) in looks[frame].items():
                if share > overlap:
                    hidden[track].append(frame)
        hidden = {t: np.array(f) for t, f in hidden.items()}
        self.members: list[np.ndarray] = []  # sample rows of each piece, in time order
        usable = np.flatnonzero(~samples["edge"])
        for track in np.unique(self.track[usable]):
            rows = usable[self.track[usable] == track]
            rows = rows[np.argsort(self.frame[rows])]
            frames = self.frame[rows]
            crossed = np.searchsorted(hidden.get(track, np.zeros(0)), frames)
            cuts = np.flatnonzero((np.diff(crossed) > 0) | (np.diff(frames) > BREAK)) + 1
            self.members += np.split(rows, cuts)

    def profile(self, rows: np.ndarray) -> np.ndarray:
        return appearance.profile(self.parts[rows], self.height[rows])


def decide(me: np.ndarray, others: list, candidates: dict, rules: Rules):
    """`candidates[key] = (profile, samples)`. Return ("accept"|"ask"|"wait", key).

    A candidate must look like me, more than any other candidate does, and more
    than it looks like anybody already seen next to me.
    """
    scored, others = [], np.array(others)
    for key, (look, count) in candidates.items():
        own = appearance.distance(me, look)
        known = appearance.nearest(look, others)
        if own <= known + rules.margin:  # otherwise it is that other person
            scored.append((own, known, count, key))
    if not scored:
        return "wait", None
    scored.sort(key=lambda s: s[0])
    own, known, count, key = scored[0]
    second = min(known, scored[1][0] if len(scored) > 1 else 1.0)
    if own <= rules.keep and second - own >= rules.margin:
        return "accept", key
    if own <= rules.plausible and count >= rules.patience:
        return "ask", key
    return "wait", None


class Rejoiner:
    """Same call as `Follower.follow`, plus `decline` for a "no, not me"."""

    def __init__(self, tracks, looks, settings, pieces: Pieces, rules: Rules = Rules(),
                 offline: bool = True):
        self.tracks, self.looks, self.set = tracks, looks, settings
        self.pieces, self.rules = pieces, rules
        self.watch = follower.Follower(tracks, looks, settings)
        self.last = self.watch.last_frame
        self.path: dict[int, int] = {}
        self.sure: dict[int, int] = {}  # the part of the path used for learning
        self.refused: set[int] = set()  # pieces the user said no to
        self.asked: int | None = None
        self.log: list = []
        self.offline = offline  # False: the first version, without looking back
        self.filled: dict[int, int] = {}
        self.begin: int | None = None  # first click
        self.gap = 0  # first frame of the current silence
        self.warned = False  # an unclear click is questioned once

    def __call__(self, start: int, track: int):
        self.path = {start: track}
        self.asked = None
        self.begin = start if self.begin is None else self.begin
        if self.offline and not self._learn_click(start, track) and not self.warned:
            apart = self._apart(start, track)
            if apart is not None and self._known()[0] is None:
                self.warned = True
                self.log.append((apart, "unclear click", track))
                return self.path, apart - 1
        return self._watch(start, track)

    def _heavy(self, frame: int, track: int) -> bool:
        entry = self.looks.get(frame, {}).get(track)
        return entry is not None and entry[1] > self.set.overlap

    def _learn_click(self, start: int, track: int) -> bool:
        """Learn the whole clean stretch around the click, before and after it."""
        p = self.pieces
        for rows in p.members:
            if len(rows) < self.rules.evidence or p.track[rows[0]] != track:
                continue
            frames = p.frame[rows]
            near = int(frames[np.argmin(np.abs(frames - start))])
            span = range(min(near, start), max(near, start) + 1)
            if len(span) > 11 or any(self._heavy(f, track) for f in span):
                continue
            stretch = [f for f in range(int(frames[0]), int(frames[-1]) + 1)
                       if track in self.tracks.get(f, {})]
            self.sure.update(dict.fromkeys(stretch, track))
            before = [self.looks[f][track][0] for f in stretch
                      if f < start and not self._heavy(f, track)]
            before = [look for look in before if look.any()][-follower.GALLERY // 2 :]
            self.watch.gallery += before
            return True
        return False

    def _apart(self, start: int, track: int) -> int | None:
        """When an overlap makes the click unclear: first frame that is clear again."""
        p = self.pieces
        heavy = self._heavy(start, track)
        clear = [int(p.frame[r[0]]) for r in p.members if len(r) >= self.rules.evidence
                 and p.track[r[0]] == track and p.frame[r[0]] > start]
        until = min(clear, default=self.last)
        for frame in range(start + 1, until):
            if track not in self.tracks.get(frame, {}):
                until = frame
                break
            heavy = heavy or self._heavy(frame, track)
        return max(until, start + 1) if heavy else None

    def decline(self, frame: int):
        if self.asked is not None:
            self.refused.add(self.asked)
        return self._search(frame)

    def _watch(self, start: int, track: int):
        while True:
            path, end = self.watch.follow(start, track)
            if end >= self.last:
                self.path.update(path)
                self.sure.update(path)
                return self.path, self.last
            now = path[max(path)]
            lost = now not in self.tracks.get(end + 1, {})
            doubt = end + 1 if lost else self._doubt_from(now, end, start)
            self.gap = doubt
            solid = {f: t for f, t in path.items() if f < doubt}
            self.path.update(solid)
            self.sure.update(solid)
            self.log.append((end, "lost" if lost else "doubt", now))
            found = self._look(doubt)
            if not isinstance(found, tuple):
                return self.path, found
            start, track = found

    def _search(self, frame: int):
        found = self._look(frame)
        if isinstance(found, tuple):
            return self._watch(*found)
        return self.path, found

    def _doubt_from(self, track: int, end: int, start: int) -> int:
        """First frame after the last overlap: a swap would have happened there."""
        frame = end
        while frame > start:
            entry = self.looks.get(frame, {}).get(track)
            if entry is None or entry[1] > self.set.overlap:
                break
            frame -= 1
        return frame + 1

    def _known(self):
        """My profile, profiles of people seen beside me, and pieces ruled out."""
        p, mine, others, out = self.pieces, [], [], set(self.refused)
        for i, rows in enumerate(p.members):
            shown = np.array([self.sure.get(int(f), -1) for f in p.frame[rows]])
            mine.append(rows[shown == p.track[rows]])
            beside = rows[(shown >= 0) & (shown != p.track[rows])]
            if len(beside) >= 2:
                out.add(i)
            if len(beside) >= self.rules.evidence:
                others.append(p.profile(beside))
            elif i in self.refused:
                others.append(p.profile(rows))
        mine = np.concatenate(mine)
        return (p.profile(mine) if len(mine) >= 3 else None), others, out

    def _fill(self, end: int, track: int, me, others: list, out: set):
        """Fill the silence before `end`, from both sides, where the track itself
        goes on and a short stretch of it is recognised as well.

        Stretches seen next to the confirmed player are ruled out; a stretch that
        looks like somebody else stops the filling, and the rest stays empty.
        """
        before = self.path.get(max((f for f in self.path if f < self.gap), default=-1))
        others = np.array(others)
        for name, frames in (
            (track, range(end - 1, self.gap - 1, -1)),
            (before, range(self.gap, end)),
        ):
            stop = {}  # frame -> does the stretch seen here look like me?
            for i, rows in enumerate(self.pieces.members):
                if not len(rows) or self.pieces.track[rows[0]] != name:
                    continue
                seen = self.pieces.frame[rows]
                rows = rows[(seen >= self.gap) & (seen < end)]
                if i in out and len(rows):
                    verdict = False
                elif len(rows) < self.rules.short:
                    continue
                else:
                    look = self.pieces.profile(rows)
                    own = appearance.distance(me, look)
                    known = appearance.nearest(look, others)
                    if own <= self.rules.keep and own <= known - self.rules.margin:
                        verdict = True
                    elif own > self.rules.plausible or known < own:
                        verdict = False
                    else:
                        continue
                stop.update(dict.fromkeys(self.pieces.frame[rows].tolist(), verdict))
            waiting, missing = {}, 0
            for f in frames:
                if stop.get(f) is False or missing > BREAK:
                    break
                if name not in self.tracks.get(f, {}):
                    missing += 1
                    continue
                missing = 0
                if f not in self.path:
                    waiting[f] = name
                if stop.get(f):
                    self._keep(waiting)
                    waiting = {}
            else:
                if name == track == before and missing == 0:
                    self._keep(waiting)  # one unbroken track, recognised on both sides

    def _keep(self, frames: dict):
        self.path.update(frames)
        self.filled.update(frames)

    def _look(self, since: int):
        """(frame, track) to continue with, or the last frame before asking."""
        p = self.pieces
        me, others, out = self._known()
        if me is None:  # too little seen of the player to recognise anybody
            self.asked = None
            return since
        open_pieces = {
            i: rows[p.frame[rows] >= since] for i, rows in enumerate(p.members) if i not in out
        }
        open_pieces = {i: r for i, r in open_pieces.items() if len(r) >= self.rules.evidence}
        for frame in range(since, self.last + 1):
            if frame % appearance.EVERY:
                continue
            candidates = {}
            for i, rows in open_pieces.items():
                seen = rows[p.frame[rows] <= frame]
                if len(seen) >= self.rules.evidence and frame - p.frame[seen[-1]] <= 10:
                    candidates[i] = (p.profile(seen[-self.rules.most :]), len(seen))
            answer, key = decide(me, others, candidates, self.rules)
            if answer == "accept":
                track = int(p.track[open_pieces[key][0]])
                first = max(since, self._doubt_from(track, frame - 1, since))
                self.path.update(  # the whole video is there, so show the wait as well
                    {f: track for f in range(first, frame) if track in self.tracks.get(f, {})}
                )
                self.log.append((frame, "accept", track))
                if self.offline:
                    self._fill(first, track, me, others, out)
                return frame, track
            if answer == "ask":
                self.asked = key
                self.log.append((frame, "ask", int(p.track[open_pieces[key][0]])))
                return frame - 1
        return self.last
