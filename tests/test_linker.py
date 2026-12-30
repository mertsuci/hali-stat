import sys
from pathlib import Path

import numpy as np

import budget
import careful
import linker
import look

ME, MATE, REF = np.eye(64)[0], np.eye(64)[1], np.eye(64)[2]


def world(spans, crowd=(), frames=300, seen=()):
    """`spans = [(track, look, first, last, x at a frame)]`; `crowd` hides (track, a, b)."""
    tracks, looks = {f: {} for f in range(frames)}, {f: {} for f in range(frames)}
    for track, _, first, last, x in spans:
        for f in range(first, last):
            tracks[f][track] = (x(f), 100, x(f) + 40, 200)
            hidden = any(t == track and a <= f < b for t, a, b in crowd)
            looks[f][track] = (None, 0.8 * hidden)
    pieces = linker.cut(tracks, looks, 0.35)
    for p in pieces:
        p.vector = next(v for t, v, a, b, _ in spans if t == p.track and a <= p.frames[0] < b)
        p.count = 10
    return linker.Match(tracks, pieces, np.stack([np.eye(3)] * frames), odds=(-4.0, 8.0),
                        seen=set(seen))


def path(match, clicks, use=linker.Use()):
    player = linker.Player(match, use)
    for frame, track in clicks:
        player.tell(frame, track)
    player.solve()
    return player


still = lambda x: lambda f: x
OTHERS = [(8, REF, 0, 300, still(900)), (9, REF, 0, 300, still(1100))]


def test_overlap_cuts_a_track_into_pieces():
    m = world([(1, ME, 0, 300, still(100))], crowd=[(1, 100, 120)])
    assert [(p.frames[0], p.frames[-1]) for p in m.pieces] == [(0, 99), (120, 299)]


def test_follows_through_a_crossing_and_fills_it():
    m = world([(1, ME, 0, 300, still(100)), *OTHERS], crowd=[(1, 100, 120)])
    shown = path(m, [(10, 1)]).shown()
    assert all(shown[f] == 1 for f in (10, 110, 299))


def test_follows_me_when_two_track_ids_swap_people():
    spans = [(1, ME, 0, 100, still(100)), (2, MATE, 0, 100, still(150)),
             (1, MATE, 100, 300, still(150)), (2, ME, 100, 300, still(100)), *OTHERS]
    m = world(spans, crowd=[(1, 95, 105), (2, 95, 105)])
    assert path(m, [(10, 1)]).shown()[250] == 2


def test_finds_me_after_a_long_absence():
    spans = [(1, ME, 0, 60, still(100)), (5, MATE, 170, 300, still(300)),
             (6, ME, 180, 300, still(600)), *OTHERS]
    m = world(spans)
    m.odds = (-8.0, 16.0)
    player = path(m, [(10, 1)])
    chance = {p.track: c for p, c in zip(m.pieces, player.likely)}
    assert chance[6] > 0.5 > chance[5]
    assert 120 not in player.shown()


def test_elimination_lowers_the_chance_of_a_place_already_taken():
    # one free piece, claimed about equally by me and by a second track that ends there
    i, j = np.array([0, 1]), np.array([2, 2])
    alone, _, _ = linker.share_out(3, i, j, np.array([3.0, 3.0]), elimination=False)
    shared, _, _ = linker.share_out(3, i, j, np.array([3.0, 3.0]))
    assert alone[0] > 0.9 and 0.3 < shared[0] < 0.55
    assert shared[0] + shared[1] <= 1.001


def test_answers_steer_the_path():
    spans = [(1, ME, 0, 60, still(100)), (5, ME, 170, 300, still(300)),
             (6, ME, 170, 300, still(600)), *OTHERS]
    m = world(spans)
    assert path(m, [(10, 1), (200, 6)]).shown()[250] == 6
    assert 5 not in path(m, [(10, 1), (200, None)]).shown().values()


def test_doubt_is_highest_between_lookalikes_and_is_asked_about():
    spans = [(1, ME, 0, 60, still(100)), (5, ME, 170, 300, still(300)),
             (6, ME, 170, 300, still(600)), *OTHERS]
    m = world(spans)
    m.odds = (-8.0, 20.0)
    player = path(m, [(10, 1)])
    ask = player.next_question(range(0, 300, 30), set())
    assert ask is not None and ask >= 170


def test_a_confirmed_careful_look_overrules_the_track_id():
    spans = [(1, ME, 0, 300, still(100)), (2, ME, 0, 300, still(150)), *OTHERS]
    crowd = [(1, 100, 110), (2, 100, 110)]
    plain = world(spans, crowd)
    number = lambda t, f: next(
        k for k, p in enumerate(plain.pieces) if p.track == t and p.frames[0] <= f <= p.frames[-1])
    swapped = {(number(1, 50), number(2, 200)), (number(2, 50), number(1, 200))}
    assert path(plain, [(10, 1)]).shown()[250] == 1
    assert path(world(spans, crowd, seen=swapped), [(10, 1)]).shown()[250] == 2


def test_only_agreement_counts_as_evidence():
    looks = [dict(piece=1, ahead=True, to=2, agree=True), dict(piece=5, ahead=False, to=4, agree=True),
             dict(piece=7, ahead=True, to=8, agree=False)]
    assert careful.evidence(looks) == {(1, 2), (4, 5)}


def test_learning_separates_people_without_labels():
    rng = np.random.default_rng(0)
    centre = rng.normal(size=(4, 20))
    piece = np.repeat(np.arange(4), 30)
    x = np.hstack([centre[piece] * 0.5, rng.normal(size=(120, 40)) * 2]).astype(np.float32)
    v = look.learn(x, np.tile(np.arange(30), 4), piece, steps=150)
    same = piece[:, None] == piece[None]
    alike = v @ v.T
    assert alike[same].mean() > alike[~same].mean() + 0.3


def test_grade_counts_silence_as_lost_not_wrong():
    tracks = {0: {1: (0, 0, 10, 20)}, 1: {1: (0, 0, 10, 20)}, 2: {1: (0, 0, 10, 20)}}
    g = budget.grade({0: 1, 2: 1}, tracks, {0: [5, 10], 1: [5, 10], 2: None}, 0)
    assert (g["wrong"], g["followed"]) == (50.0, 50.0)


def test_a_later_click_replaces_one_that_contradicts_it():
    m = world([(1, ME, 0, 200, still(100)), (2, ME, 100, 300, still(500)), *OTHERS])
    shown = path(m, [(10, 1), (150, 2)]).shown()
    assert shown and shown[250] == 2
