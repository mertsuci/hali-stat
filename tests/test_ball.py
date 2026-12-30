import sys
from pathlib import Path

import cv2
import numpy as np

import ball


def scene(frames=200, tracks=None, pan=0.0):
    plane = np.stack([np.eye(3)] * frames)
    plane[:, 0, 2] = pan * np.arange(frames)  # the camera turns right
    return ball.Scene(tracks or {}, plane)


def run(spots, s, weight=2.0):
    """`spots`: {frame: [(x, y, size, weight or None)]}"""
    rows = {f: np.array([r[:3] + (0.5,) for r in v], np.float32).reshape(-1, 4) for f, v in spots.items()}
    w = {f: np.array([r[3] if len(r) > 3 else weight for r in v], float) for f, v in spots.items()}
    return ball.follow(rows, w, s)


def test_follows_a_kick_that_changes_direction():
    x = [100 + 3 * f for f in range(50)] + [250 - 60 * f for f in range(1, 4)] + [70 + f for f in range(40)]
    path = run({f: [(v, 300, 20)] for f, v in enumerate(x)}, scene())
    assert len(path) == len(x) and all(p[3] for p in path.values())


def test_prefers_the_steady_ball_over_flashes_elsewhere():
    spots = {f: [(300 + f, 300, 20)] + ([(900, 500, 20, 2.5)] if f % 10 == 0 else []) for f in range(100)}
    assert all(p[0] < 500 for p in run(spots, scene()).values())


def test_short_gap_is_estimated_and_long_gap_stays_unknown():
    seen = [f for f in range(150) if not 40 <= f < 48 and not 90 <= f < 125]
    path = run({f: [(200 + 2 * f, 300, 20)] for f in seen}, scene())
    assert path[44][3] is False and abs(path[44][0] - 288) < 3
    assert 100 not in path and path[130][3] is True


def test_a_turning_camera_is_not_ball_movement():
    s = scene(pan=40.0)
    fixed = {f: [(1200 - 40 * f, 300, 20)] for f in range(30) if not 10 <= f < 16}
    path = run(fixed, s)
    assert set(path) == set(range(30)) and abs(path[13][0] - (1200 - 520)) < 1


def test_weak_or_single_sightings_stay_unknown():
    assert run({f: [(300, 300, 20, -0.5)] for f in range(50)}, scene()) == {}
    assert run({5: [(300, 300, 20, 3.0)]}, scene()) == {}


def test_ball_hidden_at_the_feet_of_somebody_who_walks_on():
    tracks = {f: {7: (300 + 6 * f, 100, 340 + 6 * f, 300)} for f in range(100)}
    spots = {f: [(320 + 6 * f, 295, 20)] for f in range(100) if not 30 <= f < 60}
    rows = {f: np.array([r + (0.5,) for r in v], np.float32) for f, v in spots.items()}
    stretches = {s for _, _, s, _ in ball.solve(rows, {f: np.array([2.0]) for f in rows}, scene(tracks=tracks))}
    assert len(stretches) == 1


def test_logo_that_never_moves_in_the_picture_is_dropped():
    rows = {f: np.array([[40, 46, 22, 0.6]] + ([[600 + f % 50, 300, 20, 0.6]] if f < 600 else []))
            for f in range(0, 3000, 5)}
    painted = ball.painted_on(rows, 30)
    w = ball.evidence(rows[0], scene(), 0, painted)
    assert w[0] == -10 and w[1] > 0


def test_wrong_size_counts_against_a_candidate():
    people = {0: {k: (100 * k + 50, 300 + 10 * k - (90 + 5 * k), 100 * k + 90, 300 + 10 * k) for k in range(8)}}
    s = scene(tracks=people)
    right = s.ball_size(0, 330)
    assert 10 < right < 18
    w = ball.evidence(np.array([[640, 330, right, 0.5], [640, 330, 6 * right, 0.5]]), s, 0)
    assert w[0] > w[1] + 1


def test_motion_ignores_the_camera_and_finds_the_small_mover():
    rng = np.random.default_rng(0)
    big = cv2.GaussianBlur(rng.integers(0, 255, (900, 1500), np.uint8), (0, 0), 4)
    images = []
    for n in range(3):
        view = big[100:820, 100 + 10 * n : 1380 + 10 * n].copy()
        cv2.circle(view, (400 + 40 * n, 300), 8, 255, -1)
        images.append(view)
    back, ahead = np.eye(3), np.eye(3)
    back[0, 2], ahead[0, 2] = -10, 10
    found = ball.moving(*images, back, ahead, [])
    assert any(np.hypot(r[0] - 440, r[1] - 300) < 5 for r in found)
    assert len(found) <= 3


def test_tiles_cover_the_picture_and_windows_stay_inside():
    covered = np.zeros((720, 1280), bool)
    for a, b, c, d in ball.grid(1280, 720):
        covered[b:d, a:c] = True
    assert covered.all()
    a, b, c, d = ball.window(5, 715, 1280, 720)
    assert a == 0 and d == 720 and c - a == 1280 // 3 + 120


def test_score_separates_wrong_from_unknown():
    path = {0: (100, 100, 10, True), 30: (500, 100, 10, True), 90: (1, 1, 10, True)}
    s = ball.score(path, {0: [105, 100], 30: [100, 100], 60: [9, 9], 90: None}, 0, 100, 30)
    assert (round(s["found"]), round(s["wrong"]), s["false"], s["empty"]) == (33, 50, 1, 1)
    assert s["miss"] == [(1.0, "wrong"), (2.0, "unknown")]


def test_a_resting_ball_is_not_taken_for_a_logo():
    rows = {f: np.array([[640, 400, 20, 0.9]]) if f < 900 or f % 300 < 40 else np.empty((0, 4)) for f in range(0, 5400, 5)}
    assert ball.painted_on(rows, 30) == set()


def test_caches_keep_empty_frames(tmp_path):
    table = {3: np.empty((0, 4), np.float32), 1: np.ones((2, 4), np.float32), 9: np.ones((1, 4), np.float32)}
    ball.save(tmp_path / "x.npz", table)
    back = ball.load(tmp_path / "x.npz")
    assert {f: len(v) for f, v in back.items()} == {1: 2, 3: 0, 9: 1}


def empty_weights(rows):
    return {f: np.full(len(r), 2.0) for f, r in rows.items()}


def free_flight(turn):
    """Ball going right at 12 px a frame; at frame 20 it goes on, or turns back."""
    rows = {}
    for f in range(40):
        x = 200 + 12 * f if f < 20 or not turn else 200 + 12 * 20 - 12 * (f - 20)
        rows[f] = np.array([[x, 300.0, 16, 0.8]])
    return rows


def test_glide_prefers_the_way_it_was_going_and_is_never_a_bonus():
    assert ball.glide(0.0, 1, 1.0) <= 0
    assert ball.glide(0.0, 5, 1.0) > ball.glide(4.0, 5, 1.0)


def test_two_balls_crossing_do_not_swap():
    rows = {f: np.array([[200 + 12 * f, 300.0, 16, 0.9], [680 - 12 * f, 306.0, 16, 0.6]]) for f in range(40)}
    weights = {f: np.array([2.0, 1.9]) for f in rows}
    path = ball.solve(rows, weights, scene(), ball.Rules(carry=False))
    assert {k for _, k, _, _ in path} == {0}


def test_a_turn_in_empty_space_costs_more_than_one_at_a_player():
    rows = free_flight(turn=True)
    player = {f: {5: (420, 230, 460, 312)} for f in rows}
    weights = {f: np.full(1, 0.0) for f in rows}
    for f in list(rows)[:4] + list(rows)[-4:]:
        weights[f] = np.array([1.6])
    alone = ball.solve(rows, weights, scene(), ball.Rules(carry=False))
    kicked = ball.solve(rows, weights, scene(tracks=player), ball.Rules(carry=False))
    assert len(kicked) == 40 and len(alone) < 40


def test_ball_in_the_hands_moves_with_the_player_and_names_them():
    tracks = {f: {7: (300 + 3 * f, 200, 340 + 3 * f, 300)} for f in range(101)}
    rows = {f: np.empty((0, 4)) for f in range(101)}
    for f in [*range(5), *range(96, 101)]:
        rows[f] = np.array([[330 + 3 * f, 250.0, 13, 0.9]])
    weights = {f: np.full(len(r), 2.5) for f, r in rows.items()}
    path = ball.follow(rows, weights, scene(tracks=tracks))
    x, y, _, seen, who = path[50]
    assert not seen and who == 7 and abs(x - 480) < 6 and abs(y - 250) < 6
    assert 50 not in ball.follow(rows, weights, scene(tracks=tracks), ball.PLAIN)


def test_no_carried_position_when_the_ball_left_the_player():
    tracks = {f: {7: (300, 200, 340, 300)} for f in range(41)}
    s = scene(tracks=tracks)
    assert ball.carried_spot(s, 7, 20, 0, 40, (320, 295), (335, 250)) is not None
    assert ball.carried_spot(s, 7, 20, 0, 40, (320, 295), (500, 250)) is None
