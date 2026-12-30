import numpy as np

import goals
import play
import whistle
from test_play import world


def lying_then_kicked(count=200, at=120):
    return {f: (300.0 if f < at else 300.0 + 12 * (f - at), 392.0, 12.0, True, None) for f in range(count)}


def test_a_lying_ball_that_is_kicked_is_found_and_a_rolling_one_is_not():
    scene, _ = world({1: (0, lambda f: 300)}, 200)
    found = np.flatnonzero(play.kicked(lying_then_kicked(), scene, 0, 200))
    assert len(found) and 105 <= found[0] <= 120 <= found[-1] <= 140
    rolling = {f: (100.0 + 5 * f, 392.0, 12.0, True, None) for f in range(200)}
    assert not play.kicked(rolling, scene, 0, 200).any()


def test_a_ball_hidden_before_the_kick_is_a_kick_too():
    scene, _ = world({1: (0, lambda f: 300)}, 300)
    ball = lying_then_kicked(300, 160)
    for f in range(80, 165):
        del ball[f]
    assert play.kicked(ball, scene, 0, 300)[150:165].all()


def test_things_always_at_the_same_place_by_a_goal_are_not_the_ball():
    scene, _ = world({1: (0, lambda f: 300)}, 1200)
    found = [dict(frame=f, box=[600, 300, 800, 420], goal=0) for f in range(0, 1200, 15)]
    table = {f: np.array([[620.0, 418, 6, 0.4], [300.0 + f / 2, 350, 12, 0.6]]) for f in range(1200)}
    spots = goals.fixed(table, found)
    assert len(spots) == 1 and np.allclose(spots[0], [0, 0.1, 0.983], atol=0.01)
    left = goals.without(table, found, spots, scene)
    assert all(len(r) == 1 and r[0, 1] == 350 for r in left.values())


def test_a_ball_that_stays_in_the_goal_is_a_goal_and_one_flying_past_is_not():
    scene, who = world({1: (0, lambda f: 300 + 3 * f)}, 300)
    goal = [dict(frame=f, box=[600, 300, 800, 420]) for f in range(0, 300, 15)]
    stays = {f: (min(300.0 + 5 * f, 700.0), 392.0, 12.0, True, None) for f in range(300)}
    passes = {f: (300.0 + 12 * f, 392.0, 12.0, True, None) for f in range(80)}
    assert play.netted(stays, scene, goal, 0, 300).any()
    assert not play.netted(passes, scene, goal, 0, 300).any()
    story = play.Story(stays, who, scene, 0, 300)
    stop = dict(type="stop", frame=70, chance=1.0)
    assert play.name_stops(story, [stop], goal)[0]["kind"] == "goal"
    assert play.name_stops(story, [dict(stop)], [])[0]["kind"] != "goal"


def test_after_a_goal_play_waits_for_a_kick():
    net, kick = np.zeros(1000), np.zeros(1000)
    net[100:160], kick[600:620] = play.NET, play.KICK
    wait = play.after_goal(net, kick)
    assert (wait[100:600] < 0).all() and not wait[600:].any() and not wait[:100].any()


def test_calm_play_is_learned_and_shouting_alone_is_no_goal():
    rng = np.random.default_rng(0)
    stopped = np.arange(3000) // 500 % 2 == 0
    speeds = np.exp(rng.normal(0, 0.4, (3000, 3))) * np.where(stopped, 0.3, 1.5)[:, None]
    speeds[::7, 2] = np.nan
    said = play.calm(speeds, play.learn_calm(speeds, stopped)) > 0
    assert np.mean(said == stopped) > 0.95
    scene, who = world({1: (0, lambda f: 300)}, 300)
    story = play.Story({}, who, scene, 0, 300)
    found = play.name_stops(story, [dict(type="stop", frame=100, chance=1.0)], [], np.ones(300))
    assert found[0]["kind"] != "goal"


def test_whistles_make_stopping_cheaper_around_them(monkeypatch):
    monkeypatch.setattr(play, "CALL", 2.5)
    out = play.whistled([(100, 1.0)], 300)
    assert out[90] == out[140] == play.CALL and out[80] == out[150] == 0


def test_whistle_network_learns_made_up_whistles():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.02, whistle.RATE * 20).astype(np.float32)
    model = whistle.train([(noise, [])], count=400, epochs=4)
    call = whistle.whistle(rng)
    noise[80000 : 80000 + len(call)] += 0.3 * call
    found = whistle.calls(*whistle.hear(model, noise), 0.6)
    assert any(abs(c["time"] - 5) < 1.2 for c in found)


def test_goal_is_found_where_it_was_moved_to():
    rng = np.random.default_rng(0)
    image = rng.integers(40, 60, (720, 1280, 3)).astype(np.uint8)
    goal = image.copy()
    goal[200:300, 400:404] = goal[200:300, 600:604] = goal[200:204, 400:604] = 230
    looks = [goals.look(goal, [400, 200, 604, 300])]
    value, _, box = goals.best(np.roll(goal, (50, 120), (0, 1)), looks)
    assert value > 0.8 and abs(box[0] - 520) < 6 and abs(box[1] - 250) < 6
    assert goals.best(image, looks)[0] < goals.ENOUGH


def test_play_does_not_go_on_for_a_moment_only():
    assert play.settled([True] * 50 + [False] * 5 + [True] * 50) == [True] * 105
    long = [True] * 50 + [False] * 40 + [True] * 50
    assert play.settled(long) == long


def test_a_ball_in_the_arms_of_the_keeper_is_no_goal():
    scene, keeper = world({1: (0, lambda f: 700)}, 300)
    goal = [dict(frame=f, box=[600, 300, 800, 420], goal=0) for f in range(0, 300, 15)]
    x1, y1, x2, y2 = keeper.boxes[100][next(iter(keeper.boxes[100]))]
    held = {f: ((x1 + x2) / 2, y1 + 0.4 * (y2 - y1), 12.0, True, None) for f in range(100, 300)}
    assert play.netted(held, scene, goal, 0, 300).any()
    assert not play.netted(held, scene, goal, 0, 300, keeper).any()
