import sys
from pathlib import Path

import numpy as np

import appearance
import follower
import rejoin
import scoring

NO_GRASS = np.zeros(int(np.prod(follower.GRASS_BINS)), bool)
BOX = (10, 10, 50, 110)
GREEN, RED, BLUE, BLACK, WHITE = (40, 255, 220), (30, 30, 200), (220, 60, 20), (20, 20, 20), (240, 240, 240)


def person(shirt, sleeves, shorts):
    image = np.full((120, 60, 3), shirt, np.uint8)
    image[:60, :21] = image[:60, 39:] = sleeves
    image[57:75] = shorts
    return appearance.body(image, BOX, NO_GRASS), follower.describe(image, BOX, NO_GRASS)


ME, MATE, REF = person(GREEN, RED, BLUE), person(GREEN, BLACK, BLACK), person(BLUE, WHITE, BLACK)
SETTINGS = follower.Settings(keep=0.3, margin=0.1, overlap=0.25, settle=3)


def world(spans, frames=400, crowd=()):
    """`spans = [(track, person, first, last)]`, everybody clearly visible."""
    tracks, looks = {f: {} for f in range(frames)}, {f: {} for f in range(frames)}
    rows = {k: [] for k in ("frame", "track", "height", "edge", "parts")}
    for track, (parts, look), first, last in spans:
        for f in range(first, last):
            tracks[f][track] = (100 * track, 0, 100 * track + 40, 100)
            hidden = any(t == track and a <= f < b for t, a, b in crowd)
            looks[f][track] = (look, 0.6 * hidden)
            if f % appearance.EVERY == 0 and not hidden:
                for key, value in zip(rows, (f, track, 100.0, False, parts)):
                    rows[key].append(value)
    samples = {k: np.array(v) for k, v in rows.items()}
    return tracks, looks, rejoin.Pieces(samples, looks, SETTINGS.overlap)


def make(spans, crowd=(), **options):
    tracks, looks, pieces = world(spans, crowd=crowd)
    return rejoin.Rejoiner(tracks, looks, SETTINGS, pieces, **options)


def test_distance_sees_sleeves_and_shorts_under_the_same_bib():
    assert appearance.distance(ME[0], ME[0]) < 0.01
    assert 0.3 < appearance.distance(ME[0], MATE[0]) < appearance.distance(ME[0], REF[0])


def test_finds_the_returning_player_without_asking():
    path, end = make([(1, ME, 0, 100), (2, REF, 0, 400), (3, ME, 250, 400)])(0, 1)
    assert end == 399 and path[250] == path[399] == 3 and 200 not in path


def test_waits_silently_when_only_others_are_there():
    path, end = make([(1, ME, 0, 100), (2, REF, 0, 400), (3, MATE, 250, 400)])(0, 1)
    assert end == 399 and max(path) < 100


def test_somebody_seen_beside_me_is_never_me():
    path, end = make([(1, ME, 0, 100), (2, ME, 0, 400)])(0, 1)
    assert end == 399 and set(path.values()) == {1}


def test_asks_between_two_lookalikes_and_remembers_a_no():
    follow = make([(1, ME, 0, 100), (2, ME, 200, 400), (3, ME, 200, 400)])
    path, end = follow(0, 1)
    assert 200 < end < 300 and max(path) < 100
    assert follow.asked is not None
    follow.decline(end + 1)
    assert len(follow.refused) == 1


def test_leaves_a_track_that_turned_into_somebody_else():
    follow = make([(1, ME, 0, 100), (1, REF, 100, 400), (2, ME, 100, 400)])
    path, end = follow(0, 1)
    assert end == 399 and path[399] == 2


CROWDED = dict(
    spans=[(1, ME, 0, 100), (2, REF, 0, 400), (3, ME, 110, 400)],
    crowd=[(3, 130, 250)],  # recognised for a moment, then hidden, then clear
)


def test_a_crowded_gap_is_filled_when_both_ends_are_me():
    follow = make(**CROWDED)
    path, _ = follow(0, 1)
    assert path[115] == path[200] == path[300] == 3 and follow.filled[200] == 3
    assert 200 not in make(**CROWDED, offline=False)(0, 1)[0]


def test_a_gap_stays_empty_when_the_track_was_somebody_else():
    spans = [(1, ME, 0, 100), (3, REF, 110, 130), (3, ME, 130, 400)]
    path, _ = make(spans, crowd=[(3, 125, 250)])(0, 1)
    assert path[300] == 3 and 200 not in path and 115 not in path


def test_a_click_before_an_overlap_learns_from_earlier_moments():
    spans = [(1, ME, 0, 200), (1, REF, 200, 400), (2, REF, 0, 200), (2, ME, 200, 400)]
    path, end = make(spans, crowd=[(1, 101, 220), (2, 101, 220)])(100, 1)
    assert end == 399 and path[399] == 2


def test_an_unclear_click_is_questioned_once_and_not_learned():
    spans = [(1, REF, 0, 400), (2, ME, 0, 400)]
    follow = make(spans, crowd=[(1, 90, 120), (2, 90, 120)])
    path, end = follow(100, 1)
    assert end == 119 and path == {100: 1} and not follow.sure
    path, end = follow(130, 2)
    assert end == 399 and path[399] == 2


def test_a_clear_click_is_not_questioned():
    follow = make([(1, ME, 0, 400)])
    assert follow(3, 1)[1] == 399 and not follow.warned


def test_somebody_in_front_is_cut_out():
    image = np.full((120, 60, 3), GREEN, np.uint8)
    image[:, 40:] = RED
    alone = appearance.body(np.full((120, 60, 3), GREEN, np.uint8), BOX, NO_GRASS)
    boxes = np.array([BOX, (11, 10, 51, 110), (40, 10, 80, 110)], float)
    assert len(appearance.blockers(BOX, boxes)) == 1
    seen = appearance.body(image, BOX, NO_GRASS, appearance.blockers(BOX, boxes))
    assert appearance.distance(alone, seen) < 0.01


def test_heavy_overlap_starts_a_new_piece():
    tracks, looks, _ = world([(1, ME, 0, 100)], 100)
    looks[52][1] = (ME[1], 0.9)
    samples = dict(
        frame=np.arange(0, 100, 5), track=np.ones(20, int), height=np.full(20, 100.0),
        edge=np.zeros(20, bool), parts=np.stack([ME[0]] * 20),
    )
    assert [len(m) for m in rejoin.Pieces(samples, looks, 0.25).members] == [11, 9]


def test_a_no_counts_as_a_click_and_silence_as_lost_time():
    class Asks:
        asked = 7

        def __call__(self, frame, track):
            return {0: 1}, 0

        def decline(self, frame):
            return {}, 3

    tracks = {0: {1: BOX}, 1: {}, 2: {1: BOX}, 3: {1: BOX}}
    s = scoring.score_player(tracks, {0: [30, 60], 1: None, 2: [30, 60], 3: [30, 60]}, Asks())
    assert (s["clicks"], s["followed"], s["visible"]) == (2, 1, 3)
