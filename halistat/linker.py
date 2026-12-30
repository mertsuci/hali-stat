"""Follow everybody at once, looking back and forth through the recording.

Tracks are cut wherever boxes overlap heavily. All pieces are then linked in one
global assignment, one successor each, from three kinds of evidence, all as log
odds: continuity (camera-corrected position and speed, or the same track id),
appearance, and elimination (a piece that clearly belongs to somebody else is not mine).
The clicked player's path and its uncertainty follow from the solution, so
questions can go where the answer changes most.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import bench

SHORTEST = 5  # clean frames that make a piece
LINK = 2.0  # what a link is worth: without it two separate people are assumed
NEAR = 90  # frames after which position says nothing any more
CERTAIN = 0.9  # chance above which a piece also teaches what the player looks like
SHOWN = 0.5  # chance above which a piece is shown as the player
SLIVER = 0.2  # width / height below which a box cut by the picture edge shows nobody
WIDTH = 1280  # of the picture


@dataclass
class Piece:
    track: int
    frames: np.ndarray
    vector: np.ndarray | None = None  # mean of the unit appearance vectors
    count: int = 0


@dataclass(frozen=True)
class Use:
    """What the linker may use; switched off one by one to see what each adds."""

    continuity: bool = True
    appearance: bool = True
    elimination: bool = True
    back: bool = True  # returning after an absence: compare with all that is known by now
    others: bool = True  # compare with the people seen beside the player as well


def cut(tracks: dict, looks: dict, overlap: float) -> list[Piece]:
    seen: dict = {}
    for frame in sorted(tracks):
        for track in tracks[frame]:
            if looks[frame][track][1] <= overlap:
                seen.setdefault(track, []).append(frame)
    pieces = []
    for track, frames in seen.items():
        frames = np.array(frames)
        for run in np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1):
            if len(run) >= SHORTEST:
                pieces.append(Piece(track, run))
    return sorted(pieces, key=lambda p: p.frames[0])


def camera_step(before: np.ndarray, grey: np.ndarray, points):
    """(3x3 step from `grey` back to `before` in full-size pixels, measured well?)."""
    step = np.eye(3)
    if points is not None and len(points) >= 8:
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(before, grey, points, None)
        ok = ok.ravel() == 1
        if ok.sum() >= 8:
            fit, inside = cv2.estimateAffinePartial2D(moved[ok], points[ok], ransacReprojThreshold=1.5)
            if fit is not None and inside.sum() >= 8 and inside.mean() >= 0.3:
                step[:2] = fit
                step[:2, 2] *= 2
                return step, True
    # Too fast or too blurred for single points: shift of the whole picture.
    small = [np.float32(cv2.resize(g, None, fx=0.5, fy=0.5)) for g in (before, grey)]
    window = cv2.createHanningWindow(small[0].shape[::-1], cv2.CV_32F)
    (x, y), response = cv2.phaseCorrelate(*small, window)
    if response >= 0.1:
        step[:2, 2] = -4 * x, -4 * y
    return step, False


def camera(video: str, clip: dict, tracks: dict, cache: Path):
    """Per frame a 3x3 matrix taking image points to one fixed, camera-free plane.

    Frames whose step could not be measured well (blur in a fast turn) are kept
    next to it in `*-unsure.npy`; positions across them count for less.
    """
    unsure = cache.with_name(cache.stem + "-unsure.npy")
    if not cache.exists():
        steps, doubtful, before, points = [], [], None, None
        for number, image in bench.read_frames(video, clip["first"], clip["count"]):
            grey = cv2.cvtColor(cv2.resize(image, None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY)
            step, good = (np.eye(3), True) if before is None else camera_step(before, grey, points)
            doubtful.append(not good)
            steps.append(step)
            free = np.full(grey.shape, 255, np.uint8)
            for x1, y1, x2, y2 in tracks.get(number, {}).values():
                free[max(0, int(y1 / 2)) : int(y2 / 2) + 1, max(0, int(x1 / 2)) : int(x2 / 2) + 1] = 0
            points = cv2.goodFeaturesToTrack(grey, 200, 0.01, 12, mask=free)
            before = grey
        total, out = np.eye(3), []
        for step in steps:
            total = total @ step
            out.append(total)
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, np.array(out))
        np.save(unsure, np.array(doubtful))
    return np.load(cache), np.load(unsure)


def at_edge(box, margin: float = 5) -> bool:
    return box[0] <= margin or box[2] >= WIDTH - margin


def sliver(box) -> bool:
    """Only an arm or a shoulder is left in the picture."""
    return at_edge(box) and box[2] - box[0] < SLIVER * (box[3] - box[1])


def logsumexp(x) -> float:  # scipy's is ten times slower on the tiny lists here
    x = np.asarray(x)
    top = x.max()
    return float(top + np.log(np.exp(x - top).sum())) if np.isfinite(top) else -np.inf


def move(matrix: np.ndarray, point) -> np.ndarray:
    return (matrix @ np.array([point[0], point[1], 1.0]))[:2]


@dataclass
class Match:
    """All pieces of one clip with calibrated evidence."""

    tracks: dict
    pieces: list
    plane: np.ndarray  # from camera()
    first: int = 0
    spread: tuple = ((0, 90), (0.1, 3.0))  # frames, position error in body heights
    odds: tuple = (0.0, 0.0)  # appearance log odds = a + b * similarity
    swap: float = 0.2  # share of crossings after which a track id is on somebody else
    seen: set = field(default_factory=set)  # links confirmed by careful.py
    unsure: np.ndarray | None = None  # frames whose camera step is not reliable
    outside: set = field(default_factory=set)  # pieces of people beyond the pitch
    people: float = field(init=False)

    def __post_init__(self):
        self.people = float(np.mean([len(b) for b in self.tracks.values()]))
        self.start = np.array([p.frames[0] for p in self.pieces])
        self.end = np.array([p.frames[-1] for p in self.pieces])
        self.same_track: dict = {}
        for k, p in enumerate(self.pieces):
            self.same_track.setdefault(p.track, []).append(k)
        middle = np.array([WIDTH / 2, 360, 1.0])
        step = np.zeros(len(self.plane))
        for f in range(1, len(self.plane)):
            back = np.linalg.solve(self.plane[f - 1], self.plane[f] @ middle)
            step[f] = np.hypot(*(back - middle)[:2])
        self.turned = np.cumsum(step)  # pixels the camera has swept so far
        lost = np.zeros(len(step)) if self.unsure is None else self.unsure
        self.blind = np.cumsum(lost)

    def foot(self, track, frame):
        x1, y1, x2, y2 = self.tracks[frame][track]
        return np.array([(x1 + x2) / 2, y2]), y2 - y1

    def miss(self, a: Piece, b_track: int, b_frame: int, last: int) -> float:
        """Distance in body heights between where `a` should be and where b is."""
        back = np.linalg.inv(self.plane[b_frame - self.first])
        here, _ = self.foot(a.track, last)
        old = a.frames[max(0, np.searchsorted(a.frames, last) - 10)]
        speed = np.zeros(2)
        now = move(back @ self.plane[last - self.first], here)
        if last - old >= 5:
            was = move(back @ self.plane[old - self.first], self.foot(a.track, old)[0])
            speed = (now - was) / (last - old)
        gap = b_frame - last
        there, tall = self.foot(b_track, b_frame)
        return float(np.linalg.norm(now + speed * min(gap, 15) - there) / tall)

    def continuity(self, i: int, j: int) -> float:
        """Log odds that j goes on where i stopped, against a random visible person."""
        a, b = self.pieces[i], self.pieces[j]
        last, begin = int(a.frames[-1]), int(b.frames[0])
        gap = begin - last
        crowd = range(last, begin + 1)
        if a.track == b.track and all(a.track in self.tracks.get(f, {}) for f in crowd):
            if any(last < self.start[k] < begin for k in self.same_track[a.track]):
                return -np.inf  # the pieces in between would have to be somebody else
            return float(np.log((1 - self.swap) * self.people))
        sigma = np.interp(gap, *self.spread)
        # A fast camera turn makes the expected position less exact.
        tall = max(self.foot(b.track, begin)[1], 20)
        x, y = last - self.first, begin - self.first
        turn = 0.03 * (self.turned[y] - self.turned[x]) / tall + 0.5 * (self.blind[y] - self.blind[x])
        sigma = float(np.hypot(sigma, turn))
        area = WIDTH * 400 / max(self.foot(b.track, begin)[1], 20) ** 2  # in body heights
        d = self.miss(a, b.track, begin, last)
        lost = 0.05 + 0.9 * gap / NEAR
        near = np.exp(-0.5 * (d / sigma) ** 2) / (2 * np.pi * sigma**2)
        share = self.swap if a.track in self.tracks.get(begin, {}) else 1.0
        return float(np.log(share * ((1 - lost) * near * area + lost) / self.people))

    def crossings(self):
        """(piece, index of the next piece on the same unbroken track id)."""
        for i, a in enumerate(self.pieces):
            for j in np.flatnonzero((self.start > self.end[i]) & (self.start <= self.end[i] + NEAR)):
                crowd = range(int(self.end[i]), int(self.start[j]))
                if self.pieces[j].track == a.track:
                    if all(a.track in self.tracks.get(f, {}) for f in crowd):
                        yield a, int(j)
                    break

    def alike(self, vector, count, j: int) -> float:
        other = self.pieces[j]
        if vector is None or other.vector is None:
            return 0.0
        a = vector / np.linalg.norm(vector)
        b = other.vector / np.linalg.norm(other.vector)
        trust = min(1.0, (min(count, other.count) + 1) / 4)
        return float(np.clip(trust * (self.odds[0] + self.odds[1] * (a @ b)), -6, 6))

    def edges(self, use: Use = Use()):
        """Candidate links (i, j, continuity, appearance) over short gaps."""
        out = []
        after, before = dict(self.seen), {b: a for a, b in self.seen}
        for i in range(len(self.pieces)):
            later = np.flatnonzero(self.start > self.end[i])
            close = later[self.start[later] - self.end[i] <= NEAR]
            piece = self.pieces[i]
            for j in close:
                go = self.continuity(i, j) if use.continuity else -np.log(self.people)
                if (i, j) in self.seen:
                    go = np.log(0.97 * self.people)
                elif i in after or j in before:
                    go = min(go, np.log(0.03))
                if not np.isfinite(go):
                    continue
                same = self.alike(piece.vector, piece.count, j) if use.appearance else 0.0
                out.append((i, j, go, same))
        table = np.array(out).reshape(-1, 4)
        return table[:, 0].astype(int), table[:, 1].astype(int), table[:, 2], table[:, 3]


def share_out(n: int, i, j, weight, elimination: bool = True, rounds: int = 60):
    """Turn link weights into chances: everybody has one successor, or none.

    Alternately scales rows and columns (Sinkhorn, with a spare place for "ends
    here" and "starts here"). Scaling the columns is the elimination: a piece
    that clearly belongs to somebody else has little chance left for me.
    Returns the chance of each link, and of each piece ending and starting a chain.
    """
    strength = np.exp(np.clip(weight, -30, 30))
    row, column = np.ones(n), np.ones(n)
    for _ in range(rounds):
        row = 1 / (1 + np.bincount(i, strength * column[j], n))
        if not elimination:
            break
        column = 1 / (1 + np.bincount(j, strength * row[i], n))
    row = 1 / (1 + np.bincount(i, strength * column[j], n))
    return strength * row[i] * column[j], row, column


class Player:
    """One player's path through the linked pieces, given the clicks so far."""

    def __init__(self, match: Match, use: Use = Use(), links=None):
        self.m, self.use = match, use
        self.i, self.j, self.go, self.same = links or match.edges(use)
        self.mine: set[int] = set()
        self.not_mine: set[int] = set()
        vectors = [p.vector if p.vector is not None else np.zeros(64) for p in match.pieces]
        self.unit = np.array([v / max(np.linalg.norm(v), 1e-9) for v in vectors]).reshape(-1, 64)
        self.counts = np.array([p.count for p in match.pieces])

    def tell(self, frame: int, track: int | None) -> bool:
        """The user clicked `track` at `frame`, or said they are not in view."""
        m_start, m_end = self.m.start, self.m.end
        at = np.flatnonzero((m_start <= frame) & (m_end >= frame))
        hit = [k for k in at if self.m.pieces[k].track == track]
        self.not_mine |= {int(k) for k in at if k not in hit}
        if track is not None and not hit:  # in a crowd: the nearest clear moment of that track
            away = [
                (max(self.m.start[k] - frame, frame - self.m.end[k]), k)
                for k, p in enumerate(self.m.pieces) if p.track == track
            ]
            hit = [k for gap, k in sorted(away)[:1] if gap <= 10]
        for k in hit:  # one person cannot be in two pieces at once: the new click wins
            self.mine = {
                o for o in self.mine if m_end[o] < m_start[k] or m_start[o] > m_end[k]
            }
        self.mine |= {int(k) for k in hit}
        self.not_mine -= self.mine
        return bool(hit)

    def known(self, likely):
        """(vector sum, samples) of the player: clicks, then whatever is certain by now."""
        m = self.m
        clicked = [k for k in self.mine if m.pieces[k].vector is not None]
        total = sum((m.pieces[k].vector * m.pieces[k].count for k in clicked), np.zeros(64))
        count = sum(m.pieces[k].count for k in clicked)
        if likely is not None and self.use.back and count:
            click, sure = (total.copy(), count), []
            for k in np.flatnonzero(likely >= CERTAIN):
                if k not in self.mine and m.pieces[k].vector is not None:
                    if m.alike(*click, k) > 0:  # never drift away from what was clicked
                        sure.append(int(k))
            for k in sure:
                total = total + m.pieces[k].vector * m.pieces[k].count
                count += m.pieces[k].count
        return (total, count) if count else (None, 0)

    def rivals(self, likely) -> np.ndarray:
        """Per piece, log odds of being one of the people seen beside the player."""
        m, best = self.m, np.full(len(self.m.pieces), -np.inf)
        beside = set()
        for k in np.flatnonzero(likely >= CERTAIN):
            beside |= set(np.flatnonzero((m.start <= m.end[k]) & (m.end >= m.start[k])).tolist())
        for o in beside:
            p = m.pieces[o]
            if likely[o] < 0.1 and p.vector is not None and p.count >= 3:
                best = np.maximum(best, self._alike_all(p.vector, p.count))
        return best

    def _alike_all(self, vector, count) -> np.ndarray:
        """`Match.alike` against every piece at once."""
        trust = np.minimum(1.0, (np.minimum(count, self.counts) + 1) / 4)
        a, b = self.m.odds
        odds = trust * (a + b * (self.unit @ (vector / np.linalg.norm(vector))))
        return np.where(self.unit.any(1), np.clip(odds, -6, 6), 0.0)

    def solve(self):
        """Fill `likely` (chance per piece) and `path` (best pieces in order)."""
        m, n = self.m, len(self.m.pieces)
        clicks = sorted(self.mine, key=lambda k: m.start[k])
        likely = np.zeros(n)
        likely[clicks] = 1.0
        before = None
        for _ in range(4 if self.use.back else 2):
            me, count = self.known(before)
            like_me = np.zeros(n)
            if me is not None and self.use.appearance:
                like_me = self._alike_all(me, count)
                if self.use.others and before is not None:
                    like_me = like_me - np.log(0.5 + 0.5 * np.exp(self.rivals(before)))
            enter = like_me.copy() if self.use.back else 0.5 * like_me
            like_me = 0.5 * like_me  # a chain is checked again at every piece
            for x in (like_me, enter):
                x[clicks] = 0.0
                x[list(self.not_mine | (m.outside - self.mine))] = -np.inf
            # my own pieces are compared with me, not with each other
            weight = self.go + LINK + (1 - likely[self.i]) * self.same
            chance, ends, starts = share_out(n, self.i, self.j, weight, self.use.elimination)
            with np.errstate(divide="ignore"):
                step = np.log(chance) + like_me[self.j]
            likely, path = self._walk(n, step, np.log(ends), np.log(starts), enter, clicks)
            before = likely
        self.likely, self.path = likely, path

    def _walk(self, n, step, ends, starts, enter, clicks):
        """Forward-backward and best path from the first click to the end.

        Besides direct links there is one more state, "away": out of the frame or
        not recognised. It is entered where a chain ends and left again at any
        later piece that starts a chain, as likely as one among all the people.
        Whoever stays away was none of the people who appeared in the meantime.
        """
        m = self.m
        back = starts + enter - np.log(m.people)
        stay = np.log1p(-np.exp(starts) / (m.people + 1))
        if not self.use.back:
            back, stay = back + LINK, np.zeros(n)
        first, last = clicks[0], clicks[-1]
        for k in clicks[1:]:
            back[k] = max(back[k], -8.0)  # a clicked piece can always be reached
        for k in clicks:  # nothing else can be me while a clicked piece runs
            beside = (m.start <= m.end[k]) & (m.end >= m.start[k])
            beside[k] = False
            back[beside] = -np.inf
            step = np.where(beside[self.j] | beside[self.i], -np.inf, step)
        out, into = [[] for _ in range(n)], [[] for _ in range(n)]
        for e in np.flatnonzero(np.isfinite(step)):
            out[self.i[e]].append(e)
            into[self.j[e]].append(e)
        by_start = [(int(m.start[k]), 0, k) for k in range(n)]
        by_end = [(int(m.end[k]), 1, k) for k in range(n)]  # after starts of that frame
        events = sorted(by_start + by_end)
        clicked = set(clicks)

        ahead, best = np.full(n, -np.inf), np.full(n, -np.inf)
        via: list = [None] * n  # (piece before, whether away in between)
        away, away_best, away_from = -np.inf, -np.inf, None
        for _, ending, k in events:
            if ending:
                if np.isfinite(ahead[k]):
                    away = np.logaddexp(away, ahead[k] + ends[k])
                    if best[k] + ends[k] > away_best:
                        away_best, away_from = best[k] + ends[k], k
                continue
            if k == first:
                ahead[k] = best[k] = 0.0
                continue
            terms, tops = [away + back[k]], [(away_best + back[k], away_from, True)]
            if into[k]:
                e = np.array(into[k])
                terms.append(logsumexp(ahead[self.i[e]] + step[e]))
                t = int(np.argmax(best[self.i[e]] + step[e]))
                tops.append((best[self.i[e[t]]] + step[e[t]], int(self.i[e[t]]), False))
            ahead[k] = logsumexp(terms)
            best[k], before, gone = max(tops, key=lambda x: x[0])
            via[k] = (before, gone)
            if k in clicked:  # whoever is still away now has missed this click
                away, away_best, away_from = -np.inf, -np.inf, None
            else:
                away, away_best = away + stay[k], away_best + stay[k]

        behind = np.full(n, -np.inf)
        away_later = 0.0
        for _, ending, k in reversed(events):
            if ending:
                terms = [ends[k] + away_later]
                if out[k]:
                    e = np.array(out[k])
                    terms.append(logsumexp(behind[self.j[e]] + step[e]))
                behind[k] = logsumexp(terms)
            elif k in clicked:
                away_later = back[k] + behind[k]
            else:
                away_later = np.logaddexp(away_later + stay[k], back[k] + behind[k])
        likely = np.exp(np.clip(ahead + behind - behind[first], -50, 0))
        # Staying away until the end costs something, too.
        order = np.argsort(m.start)
        later = np.append(np.cumsum(stay[order][::-1])[::-1], 0.0)
        rest = later[np.searchsorted(m.start[order], m.end, side="right")]
        final = best + ends + rest
        final[m.start < m.start[last]] = -np.inf
        k, path = int(np.argmax(final)), []
        while k is not None:
            path.append(k)
            k = via[k][0] if via[k] else None
        return likely, path[::-1]

    def toss_up(self, k: int) -> bool:
        """Somebody else on screen at that time is more than half as likely."""
        m = self.m
        beside = (np.minimum(m.end, m.end[k]) - np.maximum(m.start, m.start[k])) >= SHORTEST
        beside[k] = False
        return bool(beside.any() and self.likely[beside].max() > 0.5 * self.likely[k])

    def shown(self, sure: float = SHOWN) -> dict:
        """{frame: track} for likely pieces and the crossings between them."""
        m, out = self.m, {}
        # The single best path can miss pieces that are likely over all paths together.
        keep = [k for k in np.flatnonzero(self.likely >= sure).tolist() if not self.toss_up(k)]
        chain = sorted({*keep, *map(int, self.path)}, key=lambda k: m.start[k])
        joined = set(zip(self.path, self.path[1:]))
        for k in keep:
            out.update(dict.fromkeys(m.pieces[k].frames.tolist(), m.pieces[k].track))
        for a, b in zip(chain, chain[1:]):
            begin, end = int(m.end[a]) + 1, int(m.start[b])
            if (a, b) not in joined and m.pieces[a].track != m.pieces[b].track:
                continue
            if a not in keep or b not in keep or end - begin > NEAR:
                continue
            s, t = m.pieces[a].track, m.pieces[b].track
            both = [f for f in range(begin, end) if {s, t} <= m.tracks.get(f, {}).keys()]
            change = end
            if s != t:  # change over where the two boxes are closest
                gap = lambda f: np.linalg.norm(m.foot(s, f)[0] - m.foot(t, f)[0])
                change = min(both, key=gap) if both else begin + sum(
                    s in m.tracks.get(f, {}) for f in range(begin, end)
                )
            for f in range(begin, end):
                track = s if f < change else t
                if track in m.tracks.get(f, {}):
                    out[f] = track
        return {f: t for f, t in out.items() if not sliver(m.tracks[f][t])}

    def gaps(self, first: int, last: int, shortest: int = 15) -> list[dict]:
        """Every stretch without the player, so that no loss stays silent.

        "left": walked out at the picture edge and nobody like them is around.
        "unclear": there are candidates; `question` holds a moment and their boxes.
        "not found": not at the edge, and nobody to suggest either.
        """
        m, shown = self.m, self.shown()
        marks = [f for f in sorted(shown) if first <= f <= last]
        out, before = [], None
        for after in marks + [None]:
            a = first if before is None else before + 1
            b = last if after is None else after - 1
            if b - a + 1 >= shortest:
                out.append(self._gap(a, b, before, after, shown))
            before = after
        return out

    def _gap(self, a, b, before, after, shown) -> dict:
        m = self.m
        # Boxes cut to a sliver are hidden, so look at the last whole pixel margin.
        near = lambda f: f is not None and at_edge(m.tracks[f][shown[f]], 40)
        inside = np.flatnonzero((m.end >= a) & (m.start <= b))
        inside = [k for k in inside if k not in self.not_mine and k not in m.outside]
        me, count = self.known(self.likely)
        like = self._alike_all(me, count) if me is not None else np.zeros(len(m.pieces))
        worth = [k for k in inside if self.likely[k] >= 0.1 or like[k] >= 1.5]
        worth.sort(key=lambda k: -(self.likely[k] + 0.05 * like[k]))
        best: dict = {}  # one entry per person on screen, best first
        for k in worth:
            best.setdefault(m.pieces[k].track, int(k))
        gap = dict(first=int(a), last=int(b), kind="unclear", question=None)
        if not best:
            gone = before is None or near(before)
            gap["kind"] = "left" if gone and (after is None or near(after)) else "not found"
            return gap
        top = next(iter(best.values()))
        frames = [f for f in m.pieces[top].frames.tolist() if a <= f <= b]
        frames = frames or m.pieces[top].frames.tolist()
        there = lambda f: sum(t in m.tracks[f] for t in list(best)[:3])
        frame = max(frames, key=lambda f: (there(f), m.foot(m.pieces[top].track, f)[1]))
        here = [t for t in best if t in m.tracks[frame]][:3]
        gap["question"] = dict(frame=int(frame), candidates=[
            dict(track=int(t), box=[float(v) for v in m.tracks[frame][t]],
                 chance=round(float(self.likely[best[t]]), 2)) for t in here
        ])
        return gap

    def doubt(self, frames) -> np.ndarray:
        """Chance, per frame, that the best answer (somebody or nobody) is not right."""
        out = np.zeros(len(frames))
        for x, frame in enumerate(frames):
            here = self.likely[(self.m.start <= frame) & (self.m.end >= frame)]
            chances = np.append(here, max(0.0, 1 - here.sum()))
            out[x] = 1 - chances.max()
        return out

    def next_question(self, frames, asked: set) -> int | None:
        """The clearest frame inside the stretch with the most doubt in total."""
        frames = np.asarray(frames)
        doubt = self.doubt(frames)
        doubt[np.isin(frames, list(asked))] = 0
        best, value, run = None, 0.05, []
        for x in range(len(frames) + 1):
            if x < len(frames) and doubt[x] > 0.05:
                run.append(x)
                continue
            if run and doubt[run].sum() > value:
                value, best = doubt[run].sum(), run
            run = []
        if best is None:
            return None
        return int(frames[max(best, key=lambda x: doubt[x])])


def calibrate(match: Match, vectors, frame, owner, checked) -> None:
    """Set position spread and appearance odds from clean pieces, without labels."""
    gaps, error = (3, 10, 20, 40, 60, 90), []
    long = [p for p in match.pieces if len(p.frames) >= 120]
    for gap in gaps:
        d = [
            match.miss(p, p.track, int(p.frames[k + gap]), int(p.frames[k]))
            for p in long for k in range(15, len(p.frames) - gap, 40)
        ]
        error.append(max(0.05, np.median(d) / 1.18) if d else 0.02 * gap)  # Rayleigh median
    match.spread = (gaps, tuple(error))
    x, y = [], []
    by = {p: np.flatnonzero(owner == p) for p in checked}
    by = {p: r for p, r in by.items() if len(r) >= 6}
    mean = lambda r: (v := vectors[r].mean(0)) / np.linalg.norm(v)
    for p, r in by.items():
        early, late = r[: len(r) // 3], r[-(len(r) // 3) :]
        x.append(mean(early) @ mean(late))
        y.append(1)
        for q, s in by.items():
            if q != p and frame[s[0]] <= frame[r[-1]] and frame[r[0]] <= frame[s[-1]]:
                x.append(mean(early) @ mean(s))
                y.append(0)
    x, y = np.array(x), np.array(y)
    if y.min() == y.max():
        return
    weight = np.where(y == 1, 0.5 / y.sum(), 0.5 / (1 - y).sum())
    a, b = 0.0, 1.0
    for _ in range(3000):  # logistic regression with both classes weighing the same
        wrong = 1 / (1 + np.exp(-(a + b * x))) - y
        a, b = a - 2 * (weight * wrong).sum(), b - 2 * ((weight * wrong * x).sum() + 0.002 * b)
    match.odds = (float(a), float(b))
