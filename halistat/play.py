"""Who has the ball and what happened to it, also where it was not seen.

One model over the whole recording: at every frame the ball is with a person,
loose, or out. The most plausible story is solved with a Viterbi search, so a
gap is explained by what came before and after it. See README.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SHIRT = 1  # row of appearance.PARTS
OTHER = 2  # team number of referees, goalkeepers and everybody else


# ---------------------------------------------------------------------- teams


def group(looks: np.ndarray, weight: np.ndarray, near: float = 0.55) -> np.ndarray:
    """Greedy groups of alike colour histograms; group 0 has the most weight."""
    root = np.sqrt(looks / np.maximum(looks.sum(1, keepdims=True), 1e-6))
    centres = []
    left = np.ones(len(root), bool)
    while left.any() and len(centres) < 8:
        alike = root @ root[left].T >= 1 - near**2
        best = np.flatnonzero(left)[(alike * (weight * left)[:, None]).sum(0).argmax()]
        centre = root[best]
        for _ in range(5):
            mine = left & (root @ centre >= 1 - near**2)
            if not mine.any():
                break
            centre = (root[mine] * weight[mine, None]).sum(0)
            centre /= np.linalg.norm(centre)
        centres.append(centre)
        left &= root @ centre < 1 - near**2
        left[best] = False
    alike = root @ np.array(centres).T
    label = alike.argmax(1)
    order = np.argsort([-weight[label == k].sum() for k in range(len(centres))])
    return np.argsort(order)[label]


def teams(samples: dict, pieces: list, outside: set) -> dict:
    """{piece: 0, 1 or OTHER}; the two commonest shirts on the pitch are the teams."""
    use, looks, weight = [], [], []
    for k, p in enumerate(pieces):
        if k in outside:
            continue
        rows = (samples["track"] == p.track) & (samples["frame"] >= p.frames[0]) & (samples["frame"] <= p.frames[-1])
        shirts = samples["parts"][rows, SHIRT]
        w = np.sqrt(samples["height"][rows]) * (shirts.sum(1) > 0.5)
        if w.sum() > 0:
            use.append(k)
            looks.append((shirts * w[:, None]).sum(0) / w.sum())
            weight.append(w.sum())
    label = group(np.array(looks), np.array(weight))
    return {k: min(int(g), OTHER) for k, g in zip(use, label)}


# -------------------------------------------------------------------- players


class People:
    """Who is where: chains of track pieces with a team, gaps filled."""

    def __init__(self, tracks: dict, pieces: list, outside: set, chains: list, team: dict, bridge: int = 60):
        self.team: dict = {}
        self.boxes: dict = {}  # frame -> {person: box}
        self.span: dict = {}
        self.role: dict = {}  # (track, frame) -> team or -1
        for k in outside:
            self.role.update({(pieces[k].track, f): -1 for f in pieces[k].frames})
        for who, chain in enumerate(chains):
            mine = [k for k in chain if k not in outside]
            if not mine:
                continue
            votes = np.zeros(3)
            for k in mine:
                if k in team:
                    votes[team[k]] += len(pieces[k].frames)
            self.team[who] = int(votes.argmax()) if votes.any() else OTHER
            known = {f: tracks[f][pieces[k].track] for k in mine for f in pieces[k].frames}
            if votes.any():
                self.role.update({(pieces[k].track, f): self.team[who] for k in mine for f in pieces[k].frames})
            frames = sorted(known)
            self.span[who] = frames[0], frames[-1]
            for f in frames:
                self.boxes.setdefault(f, {})[who] = known[f]
            for a, b in zip(frames, frames[1:]):
                if 1 < b - a <= bridge:
                    for f in range(a + 1, b):
                        w = (f - a) / (b - a)
                        box = (1 - w) * np.array(known[a]) + w * np.array(known[b])
                        self.boxes.setdefault(f, {})[who] = tuple(box)


# ---------------------------------------------------------------------- model

LOOSE = -1
KEEP = 0.2  # neighbouring frames say nearly the same: five count as one
# Costs per frame, as minus the log of how often it happens: a holder loses the
# ball every few seconds, play stops about twice a minute.
PICK, DROP, STEAL = 4.0, 4.5, 6.0  # winning, losing and taking the ball
STOP, RESTART = 7.0, 6.0  # play stopping and going on
SEEN = 1.5  # both are this much cheaper while the ball is seen: the eye decides
HIDDEN = 0.8  # an unseen ball is rarely loose: in the open it would be seen
FASTEST = 0.4  # body heights a kicked ball travels in a frame, about 20 m/s


BLUR = 7  # frames looked at before and after a touch
SWAY = 2.0  # most that one frame may say about calm, in log odds
CALM = 0.12  # weight per frame of the calm-play cue
CALL = 0.0  # discount for a whistle: 2.5 did not help on two sections, the next pitch may whistle too
KICK, NET = 6.0, 6.0  # so does a lying ball that is kicked away, or a ball in the goal
WAIT = 10.0  # going on after a goal without such a kick, at first; nothing after LONGEST
SOONEST, LONGEST = 450, 1350  # frames until the kick-off after a goal
UNSEEN = 150  # frames a ball may be hidden before the kick


class Cues:
    """Hints about stopped play, none of them decisive.

    calm: log odds per frame that play is stopped, from how fast people and ball
    move; stop, go: how much cheaper it is to stop or go on at a frame.
    """

    def __init__(self, calm=None, stop=None, go=None):
        self.calm, self.stop, self.go = calm, stop, go


def whistled(whistles: list, count: int, before: int = 15, after: int = 45) -> np.ndarray:
    """Discount per frame; people stop a little after the whistle, sometimes before it."""
    out = np.zeros(count)
    for frame, chance in whistles:
        a, b = max(0, frame - before), max(0, frame + after)
        out[a:b] = np.maximum(out[a:b], CALL * chance)
    return out


def kicked(path: dict, scene, first: int, last: int) -> np.ndarray:
    """Discount where a ball that lay still for a second is suddenly fast."""
    out = np.zeros(last - first)
    seen = lambda f: f in path and path[f][3]

    def way(a, b):
        tall = (scene.ball_size(b, path[b][1]) or 12.0) / 0.126
        return np.linalg.norm(scene.carry(path[a][:2], a, b)[0] - path[b][:2]) / tall

    last_seen = None
    for f in range(first, last - 12):
        if f >= first + 30 and last_seen is not None and seen(f) and 15 < f - last_seen <= UNSEEN:
            # hidden, by the referee perhaps, and fast when seen again at about the same place
            then = [n for n in range(f + 9, f + 13) if seen(n)]
            if then and way(last_seen, f) < 2 and way(f, then[0]) > 0.7:
                out[max(0, f - first - 20) : f - first + 12] = KICK
        if seen(f):
            last_seen = f
        if f < first + 30:
            continue
        now = [n for n in range(f, f + 4) if seen(n)]
        then = [n for n in range(f + 9, f + 13) if seen(n)]
        rest = [n for n in range(f - 30, f, 3) if seen(n)]
        if not now or not then or len(rest) < 6:
            continue
        if max(way(n, now[0]) for n in rest) < 0.25 and way(now[0], then[0]) > 0.7:
            out[max(0, f - first - 8) : f - first + 12] = KICK
    return out


def in_arms(people, f: int, spot, legs: float = 0.2) -> bool:
    """Is the ball on somebody's body above the shins? A keeper who holds it stands in front of the goal."""
    boxes = people.boxes.get(f, {}).values() if people else ()
    return any(x1 < spot[0] < x2 and y1 < spot[1] < y2 - legs * (y2 - y1) for x1, y1, x2, y2 in boxes)


def netted(path: dict, scene, goals: list, first: int, last: int, people=None) -> np.ndarray:
    """Discount where the ball gets into a goal frame and is seen there for a while, held by nobody."""
    inside = np.array([f in path and path[f][3] and not in_arms(people, f, path[f]) and within(scene, goals, f, path[f]) for f in range(first, last)])
    out = np.zeros(last - first)
    for k in np.flatnonzero(inside):
        if inside[k : k + 90].sum() >= 20 and not inside[max(0, k - 90) : k].any():
            out[max(0, k - 45) : k + 15] = NET
    return out


def after_goal(net: np.ndarray, kick: np.ndarray, longest: int = LONGEST) -> np.ndarray:
    """After a goal play goes on with a kick of a lying ball, not when somebody fetches it."""
    out = np.zeros(len(net))
    for k in np.flatnonzero((net > 0) & (np.append(0, net[:-1]) == 0)):
        later = np.flatnonzero(kick[k + SOONEST : k + longest])  # sooner somebody only kicks it out of the net
        end = min(len(net), k + SOONEST + (later[0] if len(later) else longest - SOONEST))
        # no kick-off comes within a quarter of a minute; later less and less sure, the goal may have been none
        out[k:end] = -WAIT * np.minimum(1, (longest - np.arange(end - k)) / (longest - SOONEST))
    return out


def cues(path: dict, people: People, scene, goals: list, whistles: list, learned: dict, first: int, last: int) -> Cues:
    """Everything together; whistles are [(frame, chance)]."""
    kick, net = kicked(path, scene, first, last), netted(path, scene, goals, first, last, people)
    call = whistled([(f - first, c) for f, c in whistles], last - first)
    wait = after_goal(net, kick)
    still = calm(pace(path, people, scene, first, last), learned)
    still = np.where(wait < 0, np.maximum(still, 0.5), still)  # running back or fetching the ball is not play
    return Cues(still, call + net, call + kick + wait)


def hints(video: str, clip: dict, out: Path, begins: float = 0) -> tuple[list, np.ndarray | None]:
    """`begins`: where the clip begins in `video`, in seconds, if that is a longer recording.

    [(frame, chance)] of the whistles and the commentator's loudness; empty without sound."""
    import whistle

    first, fps, count = clip["first"], clip["fps"], clip["count"]
    try:
        x = whistle.sound(video, begins + first / fps, begins + (first + count) / fps)
    except IndexError:  # no sound in the file
        return [], None
    cache = out / "whistle.json"
    if not cache.exists():
        cache.write_text(json.dumps(whistle.listen(x)))
    calls = json.loads(cache.read_text())
    return [(first + int((c["time"] - 0.3) * fps), c["chance"]) for c in calls], whistle.shouting(x, fps, count)


def within(scene, goals: list, f: int, spot) -> bool:
    import goals as finder

    for g in goals:
        if abs(g["frame"] - f) > finder.CARRY:
            continue
        x1, y1, x2, y2 = g["box"]
        (x1, y1), (x2, y2) = scene.carry([(x1, y1), (x2, y2)], g["frame"], f)
        if x1 < spot[0] < x2 and y1 < spot[1] < y2:
            return True
    return False


def pace(path: dict, people: People, scene, first: int, last: int, half: int = 15, every: int = 5) -> np.ndarray:
    """Per frame: median and top speed of the players and speed of the ball, in body
    heights per second with the camera taken out; NaN where it is not known."""
    grid, rows = np.arange(first, last, every), []
    for f in grid:
        a, b = max(first, int(f) - half), min(last - 1, int(f) + half)
        old, new, speeds = people.boxes.get(a, {}), people.boxes.get(b, {}), []
        for w in set(old) & set(new):
            p, q = old[w], new[w]
            if people.team[w] == OTHER or min(p[0], q[0]) < 4 or max(p[2], q[2]) > 1276:
                continue
            was = scene.carry([((p[0] + p[2]) / 2, p[3])], a, b)[0]
            tall = max(q[3] - q[1], 20)  # up and down the picture counts double, it is seen at a slant
            speeds.append(np.hypot((q[0] + q[2]) / 2 - was[0], 2 * (q[3] - was[1])) / tall * 30 / (b - a))
        row = [np.median(speeds), max(speeds), np.nan] if len(speeds) >= 3 else [np.nan] * 3
        if a in path and b in path:
            was = scene.carry(path[a][:2], a, b)[0]
            tall = (scene.ball_size(b, path[b][1]) or 12.0) / 0.126
            row[2] = np.hypot(*(np.array(path[b][:2]) - was)) / tall * 30 / (b - a)
        rows.append(row)
    return np.array(rows)[np.minimum(np.arange(last - first) // every, len(rows) - 1)]


def table_of(speeds: np.ndarray, middle, spread) -> np.ndarray:
    logs = (np.log(np.minimum(speeds, 8) + 0.1) - middle) / spread
    gone = np.isnan(logs)
    return np.column_stack([np.ones(len(logs)), np.where(gone, 0, logs), gone])


def learn_calm(speeds: np.ndarray, stopped: np.ndarray, weight: np.ndarray | None = None) -> dict:
    """Logistic regression; stopped and running play count the same."""
    logs = np.log(np.minimum(speeds, 8) + 0.1)
    middle, spread = np.nanmean(logs, 0), np.nanstd(logs, 0)
    x, y = table_of(speeds, middle, spread), stopped.astype(float)
    each = np.where(stopped, 0.5 / max(stopped.mean(), 1e-9), 0.5 / max(1 - stopped.mean(), 1e-9)) / 30
    each = each if weight is None else each * weight
    w = np.zeros(x.shape[1])
    for _ in range(30):
        q = 1 / (1 + np.exp(-x @ w))
        w += np.linalg.solve((x * (each * q * (1 - q))[:, None]).T @ x + np.eye(len(w)), x.T @ (each * (y - q)) - w)
    return dict(middle=middle.tolist(), spread=spread.tolist(), weights=w.tolist())


def calm(speeds: np.ndarray, learned: dict) -> np.ndarray:
    return np.clip(table_of(speeds, learned["middle"], learned["spread"]) @ np.array(learned["weights"]), -SWAY, SWAY)


def offset(box, spot):
    """Ball seen from the feet, in heights of that person."""
    tall = max(box[3] - box[1], 1)
    return (spot[0] - (box[0] + box[2]) / 2) / tall, (box[3] - spot[1]) / tall


class Story:
    """Costs of every state in every frame, and searches over them.

    States are (person or LOOSE, stopped or not); `path` is the ball from ball.py.
    """

    def __init__(self, path: dict, people: People, scene, first: int, last: int, cues: Cues | None = None):
        self.path, self.people, self.scene = path, people, scene
        self.cues = cues or Cues()
        self.first, self.last = first, last
        self.kinks = self._kinks()
        self.known = np.array(sorted(f for f in path if path[f][3] and first <= f < last))
        self.states, self.cost = [], []
        for f in range(first, last):
            names, cost = self._frame(f)
            self.states.append(names)
            self.cost.append(cost)
        self.links = [self._link(k) for k in range(len(self.states) - 1)]

    def _possible(self, f, box) -> float:
        """Cost of an unseen ball being with somebody, from where it was and will be seen.

        It must have had time to get there and to go on to where it shows up again,
        and people on that way are more likely than people off it.
        """
        at = int(np.searchsorted(self.known, f))
        foot = np.array([(box[0] + box[2]) / 2, box[3] - 0.1 * (box[3] - box[1])])
        ends, cost, way = [], 0.1, 0.0
        for n in ([self.known[at - 1]] if at else []) + ([self.known[at]] if at < len(self.known) else []):
            spot = self.scene.carry(self.path[int(n)][:2], int(n), f)[0]
            tall = (self._tall(f, spot[1]) + box[3] - box[1]) / 2
            apart = np.linalg.norm(foot - spot) / tall
            cost += 0.5 * max(0.0, apart - 0.4 - FASTEST * abs(f - int(n))) ** 2 / 0.12
            way += apart
            ends.append(spot / tall)
        if len(ends) == 2:
            way -= np.linalg.norm(ends[0] - ends[1])
        return min(60.0, cost + 0.4 * max(0.0, way - 0.5))

    def _tall(self, f, y):
        return (self.scene.ball_size(f, y) or 12.0) / 0.126

    def step(self, a, b, f):
        """Way of the ball from frame a to b, camera taken out, in body heights."""
        old, new = (self.scene.carry(self.path[n][:2], n, f)[0] for n in (a, b))
        return (new - old) / self._tall(f, self.path[f][1])

    def _kinks(self) -> dict:
        """Frames where the ball turns or changes speed at once: somebody touched it.

        The moment itself is often blurred or hidden, so the ways a little before
        and a little after are compared.
        """
        jump = {}
        seen = lambda f: f in self.path and self.path[f][3]
        for f in range(self.first, self.last):
            before = [n for n in range(f - BLUR, f + 1) if seen(n)]
            after = [n for n in range(f, f + BLUR + 1) if seen(n)]
            if len(before) < 2 or len(after) < 2 or before[-1] - before[0] < 3 or after[-1] - after[0] < 3:
                continue
            a, b, c, d = before[max(0, len(before) - 5)], before[-1], after[0], after[min(4, len(after) - 1)]
            if b - a < 3 or d - c < 3:
                continue
            tall = self._tall(c, self.path[c][1])
            spot = [self.scene.carry(self.path[n][:2], n, c)[0] / tall for n in (a, b, c, d)]
            jump[f] = 4 * float(np.linalg.norm((spot[3] - spot[2]) / (d - c) - (spot[1] - spot[0]) / (b - a)))
        return {
            f: min(7.0, 5 * (v - 0.25)) for f, v in jump.items()
            if v > 0.25 and v == max(jump.get(n, 0) for n in range(f - 4, f + 5))
        }

    def _frame(self, f):
        boxes, spot = self.people.boxes.get(f, {}), self.path.get(f)
        who = list(boxes)
        if spot is None:
            person, loose = np.array([self._possible(f, boxes[w]) for w in who]), HIDDEN
            stopped, going = 0.3, 0.3
        else:
            sure = 1.0 if spot[3] else 0.4
            person = np.empty(len(who))
            high = np.zeros(len(who))
            for k, w in enumerate(who):
                x1, y1, x2, y2 = boxes[w]
                tall = max(y2 - y1, 1)
                gap = np.hypot(max(x1 - spot[0], 0, spot[0] - x2), max(y1 - spot[1], 0, spot[1] - y2)) / tall
                high[k] = offset(boxes[w], spot)[1]
                away = 0.0
                near = [n for n in (f - 5, f + 5) if n in self.path and w in self.people.boxes.get(n, {})]
                if len(near) == 2:
                    a, b = (np.array(offset(self.people.boxes[n][w], self.path[n])) for n in near)
                    away = float(np.linalg.norm(b - a))
                person[k] = min(60.0, 0.5 * (gap / 0.12) ** 2 + 0.8 * high[k] ** 2 + 2.0 * min(away, 1.5) ** 2)
            fast = None
            if f - 5 in self.path and f + 5 in self.path:
                fast = float(np.linalg.norm(self.step(f - 5, f + 5, f)))  # heights in a third of a second
            loose = 1.6
            person, loose = person * sure, loose * sure
            still = 0.3 if fast is None else (0.0 if fast < 0.15 else min(2.0, 2.5 * fast))
            going = 0.3 if fast is None else (0.9 if fast < 0.15 else 0.2)
            stopped = np.array([still] * (len(who) + 1))
            hands = (high > 0.35) & (person < 1.5)
            stopped[:-1] -= 0.8 * hands
            stopped[:-1] -= 0.8 * np.array([self.people.team[w] == OTHER for w in who], bool) if who else 0
        both = np.append(person, loose)
        if self.cues.calm is not None:  # says more than the speed of the ball alone
            stopped = stopped - (0.0 if spot is None else still) - CALM / KEEP * self.cues.calm[f] / 2
            going = (0.3 if spot is None else 0.0) + CALM / KEEP * self.cues.calm[f] / 2
        names = [(w, m) for m in (0, 1) for w in [*who, LOOSE]]
        cost = KEEP * np.concatenate([both + going, both + stopped])
        if f in self.kinks:  # a loose ball does not turn on its own
            cost[len(who)] += self.kinks[f]
        return names, cost

    def _link(self, k):
        f = self.first + k
        before, after = self.states[k], self.states[k + 1]
        n, m = len(before) // 2, len(after) // 2
        old, new = self.people.boxes.get(f, {}), self.people.boxes.get(f + 1, {})
        one = np.empty((n, m))
        ease = SEEN if f in self.path and self.path[f][3] else 0.0
        for i, (p, _) in enumerate(before[:n]):
            for j, (q, _) in enumerate(after[:m]):
                if p == q:
                    one[i, j] = 0.0
                elif q == LOOSE:
                    one[i, j] = DROP - ease
                elif p == LOOSE:
                    one[i, j] = PICK - ease
                else:
                    a, b = old[p], new[q]
                    apart = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, a[3] - b[3]) / max(b[3] - b[1], 1)
                    if self.continues(p, q) and apart < 0.5:
                        one[i, j] = 0.3
                    else:
                        one[i, j] = STEAL - ease + 3 * max(0.0, apart - 0.5)
        ease = [0.0 if c is None else c[k] for c in (self.cues.stop, self.cues.go)]
        return np.block([[one, one + STOP - ease[0]], [one + RESTART - ease[1], one]])

    def continues(self, p, q) -> bool:
        """Can q be the same person as p, picked up again by the tracker?"""
        span = self.people.span
        return span[q][0] >= span[p][1] - 2 and self.people.team[p] == self.people.team[q]

    def best(self) -> list:
        value, back = -self.cost[0], []
        for link, cost in zip(self.links, self.cost[1:]):
            total = value[:, None] - link
            back.append(total.argmax(0))
            value = total.max(0) - cost
        at = [int(value.argmax())]
        for b in back[::-1]:
            at.append(int(b[at[-1]]))
        return [names[k] for names, k in zip(self.states, at[::-1])]

    def sample(self, count: int = 200, seed: int = 0) -> list[list]:
        """Stories drawn as often as they are likely."""
        rng = np.random.default_rng(seed)
        forward = [-self.cost[0]]
        for link, cost in zip(self.links, self.cost[1:]):
            total = forward[-1][:, None] - link
            top = total.max(0)
            forward.append(top + np.log(np.exp(total - top).sum(0)) - cost)
        draw = lambda logs: (logs + rng.gumbel(size=logs.shape)).argmax(1)
        at = draw(np.repeat(forward[-1][None], count, 0))
        out = [at]
        for link, value in zip(self.links[::-1], forward[-2::-1]):
            at = draw(value[None] - link[:, at].T)
            out.append(at)
        table = np.array(out[::-1])
        return [[names[k] for names, k in zip(self.states, table[:, c])] for c in range(count)]


# --------------------------------------------------------------------- events

NAMES = {"pass": "pas", "loss": "top kaybı", "shot": "olası şut", "stop": "oyun durdu", "start": "oyun başladı"}
KINDS = {"goal": "GOL", "foul": "faul", "out": "top dışarıda"}
BRIEF = 30  # frames that play lasts or rests at least
SURE = 0.7  # share of the stories an event needs to be counted
PLAYED = 0.5  # the same for a pass or a shot: on six unseen sections 37 of 87 passes right with 3 invented, at 0.7 25 with 1
# a loss needs SURE: at 0.5 the same sections gave no more right ones (3 of 17) and 19 instead of 11 invented
NEAR = 30  # frames within which two stories tell of the same event
VAGUE = 45  # the same to both sides for stops, whose moment is less exact


def in_goal(story: Story, goals: list, a: int, b: int) -> bool:
    """Was the ball seen inside a goal frame between a and b?"""
    spots = ((f, story.path.get(f)) for f in range(a, b))
    return any(s is not None and s[3] and within(story.scene, goals, f, s) for f, s in spots)


def settled(stops: list, least: int = BRIEF) -> list:
    """Playing or stopped per frame, less the moments too short for anybody to react."""
    out, edges = list(stops), [0, *(np.flatnonzero(np.diff(np.array(stops, int))) + 1).tolist(), len(stops)]
    for a, b in zip(edges[1:-2], edges[2:-1]):
        if b - a < least:
            out[a:b] = [out[a - 1]] * (b - a)
    return out


def told(story: Story, line: list, goals=()) -> list[tuple]:
    """Events of one story: (frame it left, frame it arrived, type, from, to)."""
    runs = []
    for k, (who, stop) in enumerate(zip([who for who, _ in line], settled([stop for _, stop in line]))):
        f = story.first + k
        if not runs or runs[-1][2:] != [who, stop]:
            runs.append([f, f, who, stop])
        runs[-1][1] = f
    out, last, mode = [], None, None
    for a, b, who, stop in runs:
        if mode is not None and stop != mode:
            out.append((a, a, "stop" if stop else "start", None, None))
            last = None
        mode = stop
        if who == LOOSE or stop:
            continue
        if last is not None and who != last[2]:
            out += change(story, last, (a, b, who), goals)
        last = (a, b, who)
    return out


def change(story, old, new, goals) -> list[tuple]:
    left, came, p, q = old[1], new[0], old[2], new[2]
    team = story.people.team
    if team[p] == OTHER:
        return []
    if in_goal(story, goals, left, min(came + 15, left + 90, story.last)):
        return [(left, came, "shot", p, q)]
    if team[q] == OTHER:
        return []
    if team[p] != team[q]:
        return [(left, came, "loss", p, q)]
    a, b = story.people.boxes[left].get(p), story.people.boxes[came].get(q)
    if a is None or b is None:
        return []
    start = story.scene.carry([((a[0] + a[2]) / 2, a[3])], left, came)[0]
    apart = np.hypot(start[0] - (b[0] + b[2]) / 2, start[1] - b[3]) / max(b[3] - b[1], 1)
    if apart < 1 or (story.continues(p, q) and apart < 1 + 0.12 * (came - left)):
        return []  # a touch in a duel, or the same person with a new number
    return [(left, came, "pass", p, q)]


def events(story: Story, goals=(), count: int = 200) -> list[dict]:
    """What the stories agree on, with the second best explanation."""
    lines = [told(story, line, goals) for line in story.sample(count)]
    everything = sorted((e[1], n, e) for n, line in enumerate(lines) for e in line)
    modes = [t for t in everything if t[2][2] in ("stop", "start")]
    plays = [t for t in everything if t[2][2] not in ("stop", "start")]
    out = agreed(story, plays, count, NEAR // 2)
    for kind in ("stop", "start"):
        out += agreed(story, [t for t in modes if t[2][2] == kind], count, VAGUE)
    return sorted(out, key=lambda e: e["frame"])


def name_stops(story: Story, found: list, goals=(), voice=None) -> list[dict]:
    """Goal, foul or out for every stop, with the reasons; chances only roughly weighed.

    A goal: the ball got into the goal and stayed there. Out: the ball is gone from
    sight, or a player holds it over the head before play goes on (throw-in). Foul:
    people of both teams were at the ball, it stays on the pitch and lies there
    until it is kicked. A shouting commentator speaks for a goal, but not alone:
    `voice` is the share of the recording that is quieter, per frame.
    """
    path, people = story.path, story.people
    net = netted(path, story.scene, goals, story.first, story.last, story.people) if goals else None
    kick = kicked(path, story.scene, story.first, story.last)

    def around(f):
        spot, out = path[f], []
        for w, box in people.boxes.get(f, {}).items():
            tall = max(box[3] - box[1], 1)
            gap = np.hypot(max(box[0] - spot[0], 0, spot[0] - box[2]), max(box[1] - spot[1], 0, spot[1] - box[3])) / tall
            out.append((gap, people.team[w], offset(box, spot)[1]))
        return sorted(out)

    starts = [e["frame"] for e in found if e["type"] == "start" and e["chance"] >= 0.5]
    for e in found:
        if e["type"] != "stop":
            continue
        f = e["frame"]
        later = min([s for s in starts if s > f], default=story.last)
        near = {n: around(n) for n in range(max(story.first, f - 45), min(later, story.last)) if n in path and path[n][3]}
        before = [v for n, v in near.items() if n < f + 15]
        both = np.mean([len({t for g, t, _ in v if g < 0.5 and t != OTHER}) == 2 for v in before]) if before else 0.0
        gone = 1 - np.mean([n in near for n in range(f + 15, min(f + 105, later))]) if later > f + 15 else 0.5
        # A ball at somebody's feet may lie behind the head of a person nearer to the camera.
        foot = lambda v: any(g < 0.4 and high < 0.2 for g, _, high in v)
        held = sum(bool(v) and v[0][0] < 0.15 and v[0][2] > 0.8 and v[0][1] != OTHER and not foot(v)
                   for n, v in near.items() if n > max(f, later - 60))
        lying = kick[max(0, later - story.first - 45) : later - story.first + 45].any()
        score = dict(goal=-3.0, out=2.0 * gone - 0.5 + 1.5 * (held >= 10), foul=3.0 * both - 0.3 + 1.0 * lying)
        if net is not None and net[max(0, f - story.first - 60) : f - story.first + 60].any():
            score["goal"] = 4.0
        loud = 0.0 if voice is None else float(voice[max(0, f - story.first - 60) : f - story.first + 210].max())
        score["goal"] += 2.0 * (loud > 0.97)
        share = np.exp(np.array(list(score.values())))
        share = dict(zip(score, share / share.sum()))
        e["kind"] = max(share, key=share.get)
        e["kinds"] = {k: round(float(v), 2) for k, v in share.items()}
        e["why"] = dict(both_teams_at_ball=round(float(both), 2), ball_gone=round(float(gone), 2), held_high=int(held),
                        lying_ball_kicked=bool(lying), voice=round(loud, 2))
    return found


def agreed(story: Story, told_all: list, count: int, reach: int) -> list[dict]:
    out, free = [], np.ones(len(told_all), bool)
    when = np.array([t[0] for t in told_all])
    side = lambda who: None if who is None else story.people.team[who]
    while free.any():
        # The moment most of the remaining stories speak of.
        tries = [(len({told_all[i][1] for i in np.flatnonzero(free & (np.abs(when - t) <= reach))}), -t)
                 for t in np.unique(when[free])]
        here = -max(tries)[1]
        group = np.flatnonzero(free & (np.abs(when - here) <= reach))
        free[group] = False
        kinds: dict = {}
        for i in group:
            _, n, e = told_all[i]
            kinds.setdefault((e[2], side(e[3])), {}).setdefault(n, e)
        ranked = sorted(kinds.items(), key=lambda kv: -len(kv[1]))
        nothing = count - len({told_all[i][1] for i in group})
        (kind, team), mine = ranked[0]
        if len(mine) < 0.15 * count:
            continue
        pairs: dict = {}
        for e in mine.values():
            pairs.setdefault(e[3:], []).append(e)
        who, same = max(pairs.items(), key=lambda kv: len(kv[1]))
        left, came = (int(np.median([e[k] for e in same])) for k in (0, 1))
        others = [(NAMES[k[0]], len(v) / count) for k, v in ranked[1:2]] + [("olay yok", nothing / count)]
        seen = np.mean([f in story.path and story.path[f][3] for f in range(left - 2, came + 3)])
        out.append(dict(
            left=left, frame=came, type=kind, team=team, giver=who[0], receiver=who[1],
            chance=len(mine) / count, people=len(same) / len(mine), second=max(others, key=lambda o: o[1]),
            seen=bool(seen >= 0.8), share_seen=float(seen),
        ))
    return out


def counts(e: dict) -> bool:
    return e["chance"] >= (PLAYED if e["type"] in ("pass", "shot") else SURE)


# ---------------------------------------------------------------- hidden ball


def holders(story: Story, count: int = 100) -> list[dict]:
    """Per frame {person or LOOSE: share of the stories}."""
    out = [{} for _ in story.states]
    for line in story.sample(count):
        for k, (who, _) in enumerate(line):
            out[k][who] = out[k].get(who, 0) + 1 / count
    return out


def hide_events(path: dict, people: People, scene, found: list, goals=(), around: int = 240) -> dict:
    """Hide the ball during every sure event that was seen; is it still told?"""
    r = dict(events=0, sure=0, thought_of=0, other=0, cases=[])
    first, last = min(people.boxes), max(people.boxes) + 1
    for e in found:
        a, b = e["left"] - 5, e["frame"] + 6
        if e["type"] not in ("pass", "loss", "shot") or not counts(e) or not e["seen"] or b - a > 75:
            continue
        blind = Story({f: v for f, v in path.items() if not a <= f < b}, people, scene,
                      max(first, a - around), min(last, b + around))
        told_blind = [g for g in events(blind, goals) if a - 15 <= g["frame"] <= b + 15 and g["type"] in ("pass", "loss", "shot")]
        same = [g for g in told_blind if g["type"] == e["type"] and g["team"] == e["team"]]
        r["events"] += 1
        r["sure"] += any(map(counts, same))
        r["thought_of"] += bool(same)
        r["other"] += any(counts(g) for g in told_blind if g not in same)
        r["cases"].append((e["frame"], e["type"], round(max([g["chance"] for g in same], default=0), 2), b - a))
    return r


def hide(path: dict, people: People, scene, first: int, last: int, length: int, goals=(), around: int = 240) -> dict:
    """Take the ball away where it was clearly seen and compare the explanations."""
    good = np.array([f in path and path[f][3] for f in range(first, last)])
    r = dict(windows=0, frames=0, person=0, team=0, stays=0, sure=0, sure_right=0,
             events=0, found=0, named=0, claimed=0, claimed_right=0)
    top = lambda shares: max(shares.items(), key=lambda kv: kv[1])
    for a in range(first + 30, last - length - 30, length):
        if good[a - 30 - first : a + length + 30 - first].mean() < 0.9:
            continue
        lo, hi = max(first, a - around), min(last, a + length + around)
        full = Story(path, people, scene, lo, hi)
        blind = Story({f: v for f, v in path.items() if not a <= f < a + length}, people, scene, lo, hi)
        real, guess = holders(full), holders(blind)
        r["windows"] += 1
        before = top(real[a - 1 - lo])[0]
        for f in range(a, a + length):
            (who, much), (mine, share) = top(real[f - lo]), top(guess[f - lo])
            if much < SURE or who == LOOSE:
                continue
            side = lambda w: LOOSE if w == LOOSE else people.team[w]
            r["frames"] += 1
            r["person"] += mine == who
            r["team"] += side(mine) == side(who)
            r["stays"] += before == who
            if share >= SURE:
                r["sure"] += 1
                r["sure_right"] += mine == who
        inside = lambda e: a - 10 <= e["left"] and e["left"] < a + length and e["frame"] < a + length + 10 and e["frame"] >= a
        plays = lambda es: [e for e in es if e["type"] in ("pass", "loss", "shot") and inside(e)]
        truth, told_blind = plays(events(full, goals, 100)), plays(events(blind, goals, 100))
        same = lambda x, y: x["type"] == y["type"] and x["team"] == y["team"] and abs(x["frame"] - y["frame"]) <= 30
        for e in filter(counts, truth):
            r["events"] += 1
            r["found"] += any(same(e, g) and counts(g) for g in told_blind)
            r["named"] += any(same(e, g) for g in told_blind)
        for g in filter(counts, told_blind):
            r["claimed"] += 1
            r["claimed_right"] += any(same(e, g) for e in truth)
    return r


# --------------------------------------------------------------------- output


def named(e: dict) -> str:
    """Turkish name; a stop gets its kind only if that is clearly the likeliest."""
    kinds = e.get("kinds")
    if e["type"] == "stop" and kinds and kinds[e["kind"]] >= 0.6:
        return KINDS[e["kind"]]
    return NAMES[e["type"]]


def reason(e: dict, fps: float, names) -> str:
    """Why the system believes this, in plain Turkish."""
    if e["type"] == "stop":
        why, text = e.get("why", {}), []
        if e.get("kinds", {}).get("goal", 0) > 0.5:
            text.append("top kaleye girdi ve orada kaldı")
        if why.get("voice", 0) > 0.97:
            text.append("spikerin sesi en yüksek anlarından birinde")
        if why.get("held_high", 0) >= 10:
            text.append("top sonra başın üstünde tutuldu (taç)")
        if why.get("ball_gone", 0) > 0.6:
            text.append("top gözden kayboldu")
        if why.get("lying_ball_kicked"):
            text.append("oyun yerde duran topla başladı")
        text = "; ".join(text) or "oyuncular ve top yavaşladı"
    elif e["type"] == "start":
        text = "top ve oyuncular yeniden hareketlendi"
    else:
        wait = (e["frame"] - e["left"]) / fps
        text = f"top {names[e['team']]} oyuncudan ayrıldı, {wait:.1f} sn sonra "
        text += {"pass": "aynı takımdan birinde", "loss": "rakip takımdan birinde",
                 "shot": "kale çerçevesinde görüldü"}[e["type"]]
        if not e["seen"]:
            text += f"; bu sürenin %{100 * (1 - e['share_seen']):.0f}'inde top görünmüyordu, öncesi ve sonrasından çıkarıldı"
    return text + f" (diğer açıklama: {e['second'][0]}, %{100 * e['second'][1]:.0f})"


def table(found: list, people: People, fps: float, clock: int, names) -> list[dict]:
    out = []
    for e in found:
        at = clock + int(e["frame"] / fps)
        out.append(dict(
            time=f"{at // 60}:{at % 60:02d}", second=round(e["frame"] / fps, 1), type=named(e), kinds=e.get("kinds"),
            team=None if e["team"] is None else names[e["team"]], giver=e["giver"], receiver=e["receiver"],
            how="görüldü" if e["seen"] else "çıkarıldı", confidence=round(e["chance"], 2),
            players_confidence=round(e["people"], 2), counted=counts(e), reason=reason(e, fps, names),
        ))
    return out


def summary(found: list, people: People, names) -> dict:
    """Sure events only, by team and by tracked person."""
    teams_, persons = {}, {}
    for e in found:
        if not counts(e) or e["type"] not in ("pass", "loss", "shot"):
            continue
        row = teams_.setdefault(names[e["team"]], dict(pas=0, top_kaybi=0, olasi_sut=0))
        key = {"pass": "pas", "loss": "top_kaybi", "shot": "olasi_sut"}[e["type"]]
        row[key] += 1
        if e["people"] >= SURE:
            who = persons.setdefault(e["giver"], dict(team=names[e["team"]], pas=0, top_kaybi=0, olasi_sut=0))
            who[key] += 1
    return dict(teams=teams_, persons=persons)


def caption(image, text: str, sure: bool) -> None:
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(FONT, 26)
    wide = int(font.getlength(text)) + 28
    x, y = (image.shape[1] - wide) // 2, image.shape[0] - 92
    part = Image.fromarray(cv2.cvtColor(image[y : y + 42, x : x + wide], cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(part)
    draw.rectangle((0, 0, wide, 42), fill=(0, 0, 0))
    draw.text((14, 5), text, font=font, fill=(255, 230, 0) if sure else (190, 190, 190))
    image[y : y + 42, x : x + wide] = cv2.cvtColor(np.array(part), cv2.COLOR_RGB2BGR)


FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def load(video: str, folder: Path, out: Path):
    """Ball path, people and goals from the caches of the earlier steps."""
    import appearance
    import ball
    import ballness
    import budget
    import stability

    match = budget.build(video, folder)
    clip = json.loads((folder / "clip.json").read_text())
    samples = appearance.extract(video, clip, match.tracks, {}, folder / "appearance" / f"{ball.COMBO}.npz")
    scene = ball.Scene.load(folder)
    people = People(scene.tracks, match.pieces, match.outside, stability.chains(match),
                    teams(samples, match.pieces, match.outside))
    scene.role = people.role
    import goals

    cache = out / "goals.json"
    if not cache.exists():
        with np.load(goals.HERE / "data" / "goal-looks.npz") as data:
            cache.write_text(json.dumps(goals.find(video, clip, [data[k] for k in sorted(data.files)])))
    found, spots = json.loads(cache.read_text()), json.loads((goals.HERE / "data" / "fixed.json").read_text())["spots"]
    path = ball.paths(out, scene, {"path": ball.Rules()}, lambda table: goals.without(table, found, spots, scene),
                      ballness.look(video, out))["path"]
    return path, people, scene, found, clip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video")
    parser.add_argument("--out", required=True, help="results folder of ball.py")
    parser.add_argument("--people", required=True, help="results folder of the player work")
    parser.add_argument("--names", default="A,B,diğer", help="names of the teams, the commonest shirt first")
    parser.add_argument("--to", help="also write a video")
    args = parser.parse_args()
    import ball
    import make_video

    to = Path(args.to).expanduser() if args.to else None
    if to and to.exists():
        raise SystemExit(f"{to} exists; not overwriting.")
    out, names = Path(args.out), args.names.split(",")
    path, people, scene, goals, clip = load(args.video, Path(args.people), out)
    first, last, fps = clip["first"], clip["first"] + clip["count"], clip["fps"]
    whistles, voice = hints(args.video, clip, out)
    learned = json.loads((Path(__file__).parent / "data" / "calm.json").read_text())
    story = Story(path, people, scene, first, last, cues(path, people, scene, goals, whistles, learned, first, last))
    found, who = name_stops(story, events(story, goals), goals, voice), holders(story)
    rows = table(found, people, fps, make_video.CLOCK, names)
    (out / "events.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    (out / "summary.json").write_text(json.dumps(summary(found, people, names), indent=1, ensure_ascii=False))
    if not to:
        return
    marks = {}
    for f in range(first, last):
        shares = who[f - first]
        best = max(shares, key=shares.get)
        box = people.boxes.get(f, {}).get(best)
        now = [(e, r) for e, r in zip(found, rows) if e["chance"] >= 0.4 and 0 <= f - e["frame"] < 1.5 * fps]
        # A sure stop stays on the picture until play goes on.
        modes = [(e, r) for e, r in zip(found, rows) if e["type"] in ("stop", "start") and counts(e) and e["frame"] <= f]
        now = now or [m for m in modes[-1:] if m[0]["type"] == "stop"]
        marks[f] = path.get(f), box if shares[best] >= 0.5 else None, shares[best] >= SURE and people.team.get(best) != OTHER, now[-1] if now else None

    def mark(image, m):
        import cv2

        spot, box, sure, event = m
        ball.ring(image, spot)
        if box is not None:
            x, y = int((box[0] + box[2]) / 2), max(16, int(box[1]) - 5)
            tip = np.array([[x, y], [x - 10, y - 15], [x + 10, y - 15]])
            cv2.fillPoly(image, [tip], (0, 230, 255) if sure else (170, 170, 170), cv2.LINE_AA)
            cv2.polylines(image, [tip], True, (0, 0, 0), 1, cv2.LINE_AA)
            if not sure:
                cv2.putText(image, "?", (x + 12, y), 0, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        if event:
            e, r = event
            text = r["type"].replace("i", "İ").upper() + (f" ({r['team']})" if r["team"] else "")
            caption(image, text + ("" if counts(e) else " ?") + ("" if e["seen"] else " - çıkarım"), counts(e))

    make_video.write(args.video, to, [[first, last - 1]], marks, fps, mark=mark)


if __name__ == "__main__":
    main()
