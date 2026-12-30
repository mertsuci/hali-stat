import sys
from pathlib import Path

import numpy as np

import follower
import scoring

GREEN, BLUE, GRASS = (40, 255, 220), (220, 60, 20), (40, 110, 60)  # BGR
NO_GRASS = np.zeros(int(np.prod(follower.GRASS_BINS)), bool)
BOX = (10, 10, 50, 110)


def look_of(shirt, shorts):
    image = np.full((120, 60, 3), shirt, np.uint8)
    image[58:, :] = shorts
    return follower.describe(image, BOX, NO_GRASS)


ME, MATE, REF = look_of(GREEN, BLUE), look_of(GREEN, (20, 20, 20)), look_of(BLUE, (20, 20, 20))
HERE, NEXT = (0, 0, 40, 100), (60, 0, 100, 100)
SETTINGS = follower.Settings(keep=0.3, margin=0.1, overlap=0.25, settle=3)


def scene(after: dict, frames=120, cross=(40, 50)):
    """Me on track 1; during `cross` covered; afterwards `after[id] = look`."""
    tracks, looks = {}, {}
    for f in range(frames):
        if f < cross[1]:
            who = {1: (ME, 0.8 if f >= cross[0] else 0.0), 2: (REF, 0.0)}
        else:
            who = {t: (look, 0.0) for t, look in after.items()}
        tracks[f] = {t: HERE if t == 1 else NEXT for t in who}
        looks[f] = who
    return tracks, looks


def follow(tracks, looks, settings=SETTINGS):
    return follower.Follower(tracks, looks, settings).follow(0, 1)


def test_keeps_the_track_when_colours_still_match():
    path, end = follow(*scene({1: ME, 2: REF}))
    assert end == 119 and path[119] == 1


def test_switches_to_the_neighbour_that_clearly_matches():
    path, end = follow(*scene({1: REF, 2: ME}))
    assert end == 119 and path[119] == 2


def test_asks_when_nobody_nearby_looks_like_me():
    path, end = follow(*scene({1: REF, 2: REF}))
    assert 50 <= end < 60 and max(path) == end


def test_does_not_judge_while_overlapping():
    path, end = follow(*scene({1: REF, 2: REF}, cross=(40, 119)))
    assert end == 119


def test_notices_a_sudden_change_without_overlap():
    tracks, looks = scene({1: REF, 2: REF}, cross=(60, 60))
    _, end = follow(tracks, looks)
    assert 60 <= end < 66


def test_asks_about_an_identical_teammate_only_when_told_to():
    tracks, looks = scene({1: ME, 2: ME})
    assert follow(tracks, looks)[1] == 119
    careful = follower.Settings(keep=0.3, margin=0.1, ambiguity=0.05, overlap=0.25, settle=3)
    assert follow(tracks, looks, careful)[1] < 60


def test_shorts_separate_teammates_with_the_same_shirt():
    f = follower.Follower({0: {1: HERE}}, {})
    f.gallery = [ME]
    assert f.distance(ME) < 0.05 < f.distance(MATE) < f.distance(REF)


def test_grass_is_learned_outside_boxes_and_removed():
    image = np.full((100, 100, 3), GRASS, np.uint8)
    image[20:90, 40:60] = GREEN
    grass = follower.grass_colours([image], [[(40, 20, 60, 90)]])
    mixed = follower.describe(image, (30, 20, 70, 90), grass)
    assert np.allclose(mixed, follower.describe(image, (40, 20, 60, 90), grass), atol=1e-3)


def test_covered_ignores_the_box_itself():
    others = np.array([HERE, (20, 0, 60, 100)], float)
    assert follower.covered(HERE, others) == 0.5


def test_windows_average_every_start_and_count_questions():
    tracks, looks = scene({1: REF, 2: ME})
    labels = {f: [20, 50] if f < 50 else [80, 50] for f in range(0, 120, 10)}
    plain = scoring.score_windows(
        tracks, labels, lambda: scoring.follow_track(tracks), 0, 120, 60
    )
    colour = scoring.score_windows(
        tracks, labels, lambda: follower.Follower(tracks, looks, SETTINGS).follow, 0, 120, 60
    )
    assert plain["starts"] == colour["starts"] == 7
    assert colour["wrong_pct"] < plain["wrong_pct"]
    assert plain["asks_per_window"] == 0
