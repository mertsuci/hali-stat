import sys
from pathlib import Path

import numpy as np

import bench
import scoring

A, B = (0, 0, 10, 20), (100, 0, 110, 20)
ON_A, ON_B = [5, 10], [105, 10]


def test_perfect_track_needs_one_click():
    tracks = {f: {1: A, 2: B} for f in range(4)}
    s = scoring.score_player(tracks, {f: ON_A for f in range(4)})
    assert (s["clicks"], s["mixups"], s["wrong"], s["followed"]) == (1, 0, 0, 4)


def test_identity_swap_is_one_mixup_until_the_track_ends():
    tracks = {0: {1: A, 2: B}, 1: {1: B, 2: A}, 2: {1: B, 2: A}, 3: {2: A}}
    s = scoring.score_player(tracks, {f: ON_A for f in range(4)})
    assert (s["mixups"], s["wrong"], s["clicks"], s["followed"]) == (1, 2, 2, 2)


def test_leaving_view_then_new_id_costs_a_click_not_a_mixup():
    tracks = {0: {1: A}, 1: {}, 2: {7: B}}
    s = scoring.score_player(tracks, {0: ON_A, 1: None, 2: ON_B})
    assert (s["clicks"], s["mixups"], s["visible"], s["found"]) == (2, 0, 2, 2)


def test_track_that_stays_after_player_left_is_a_mixup():
    tracks = {0: {1: A}, 1: {1: B}}
    s = scoring.score_player(tracks, {0: ON_A, 1: None})
    assert (s["mixups"], s["wrong"]) == (1, 1)


def test_missed_player_is_not_found():
    s = scoring.score_player({0: {1: B}}, {0: ON_A})
    assert (s["found"], s["clicks"], s["visible"]) == (0, 0, 1)


def test_tiles_keep_one_whole_box_per_player():
    people = np.array([[40, 10, 60, 50], [490, 10, 510, 50], [900, 10, 920, 50]], float)
    frame = np.tile(np.arange(1000, dtype=np.uint16)[None, :, None], (100, 1, 1))

    def fake_detector(tile):
        left, right = int(tile[0, 0, 0]), int(tile[0, -1, 0]) + 1
        seen = people[(people[:, 2] > left) & (people[:, 0] < right)].copy()
        seen[:, [0, 2]] = np.clip(seen[:, [0, 2]], left, right) - left
        return np.column_stack([seen, np.full(len(seen), 0.9)])

    got = bench.detect_tiled(fake_detector, frame, 2)
    assert np.allclose(got[np.argsort(got[:, 0]), :4], people)
