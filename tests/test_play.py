import numpy as np

import ball
import play


class Piece:
    def __init__(self, track, frames):
        self.track, self.frames = track, list(frames)


def world(people, count):
    """People as {track: (team, x at frame f)}, feet at y 400, 100 px tall."""
    tracks = {f: {t: (x(f) - 20, 300, x(f) + 20, 400) for t, (_, x) in people.items()} for f in range(count)}
    scene = ball.Scene(tracks, np.repeat(np.eye(3)[None], count, 0))
    scene.ball_size = lambda f, y: 12.6
    pieces = [Piece(t, range(count)) for t in people]
    who = play.People(tracks, pieces, set(), [[k] for k in range(len(pieces))],
                      {k: team for k, (team, _) in enumerate(people.values())})
    scene.role = who.role
    return scene, who


def kick(a, b, leave, arrive, count):
    """Ball at a's feet, straight to b, then at b's feet; everybody runs 3 px a frame."""
    x = lambda f: a if f < leave else b if f >= arrive else a + (b - a) * (f - leave) / (arrive - leave)
    return {f: (x(f) + 3 * f, 392.0, 12.0, True, None) for f in range(count)}


def plays(found):
    return [e for e in found if e["type"] in ("pass", "loss", "shot")]


def test_the_two_commonest_shirts_are_the_teams():
    rng = np.random.default_rng(0)
    base = np.eye(3).repeat(2, 1) + 0.02
    looks = np.array([base[k] + rng.random(6) * 0.05 for k in [0] * 9 + [1] * 6 + [2] * 2])
    label = play.group(looks, np.ones(17))
    assert label.tolist() == [0] * 9 + [1] * 6 + [2] * 2


def test_a_seen_pass_and_a_seen_loss():
    for team, kind in ((0, "pass"), (1, "loss")):
        scene, who = world({1: (0, lambda f: 200 + 3 * f), 2: (team, lambda f: 700 + 3 * f), 3: (1, lambda f: 1000 + 3 * f)}, 160)
        found = plays(play.events(play.Story(kick(212, 690, 60, 90, 160), who, scene, 0, 160)))
        assert [(e["type"], e["giver"], e["receiver"], e["seen"]) for e in found if play.counts(e)] == [(kind, 0, 1, True)]


def test_a_hidden_pass_is_worked_out_and_marked_as_such():
    scene, who = world({1: (0, lambda f: 200 + 3 * f), 2: (0, lambda f: 700 + 3 * f), 3: (1, lambda f: 1000 + 3 * f)}, 160)
    path = {f: p for f, p in kick(212, 690, 60, 90, 160).items() if not 55 <= f < 95}
    found = plays(play.events(play.Story(path, who, scene, 0, 160)))
    best = max(found, key=lambda e: e["chance"])
    assert best["type"] == "pass" and (best["giver"], best["receiver"]) == (0, 1) and not best["seen"]


def test_a_hidden_ball_stays_with_the_player_it_comes_back_to():
    scene, who = world({1: (0, lambda f: 200 + f), 2: (1, lambda f: 900)}, 160)
    path = {f: (212.0 + f, 392.0, 12.0, True, None) for f in range(160) if not 60 <= f < 120}
    story = play.Story(path, who, scene, 0, 160)
    assert all(play.holders(story)[f].get(0, 0) > 0.7 for f in range(70, 110))
    assert not plays(play.events(story))


def test_an_unseen_ball_cannot_be_with_somebody_too_far_away():
    scene, who = world({1: (0, lambda f: 200), 2: (0, lambda f: 1200)}, 40)
    path = {f: (212.0, 392.0, 12.0, True, None) for f in range(40) if not 15 <= f < 25}
    story = play.Story(path, who, scene, 0, 40)
    assert story._possible(20, who.boxes[20][1]) > 5 > story._possible(20, who.boxes[20][0])


def test_goal_frame_moves_with_the_camera():
    scene, who = world({1: (0, lambda f: 200)}, 20)
    story = play.Story({5: (650.0, 150.0, 12.0, True, None)}, who, scene, 0, 20)
    assert play.in_goal(story, [dict(frame=0, box=[600, 100, 700, 200])], 0, 20)
    assert not play.in_goal(story, [dict(frame=0, box=[100, 100, 200, 200])], 0, 20)


def test_unsure_events_do_not_count():
    scene, who = world({1: (0, lambda f: 200)}, 5)
    event = dict(left=1, frame=3, type="pass", team=0, giver=0, receiver=0, people=1.0, seen=True)
    assert play.summary([dict(event, chance=0.4)], who, "ABC") == dict(teams={}, persons={})
    assert play.summary([dict(event, chance=0.8)], who, "ABC")["teams"] == {"A": dict(pas=1, top_kaybi=0, olasi_sut=0)}
    assert play.counts(dict(event, chance=0.6)) and not play.counts(dict(event, type="stop", chance=0.6))


def test_card_over_the_referee_is_dropped_but_a_ball_flying_past_is_not():
    scene, _ = world({1: (2, lambda f: 300)}, 90)
    card = {f: (322.0, 290.0, 7.0, True, None) for f in range(60)}
    assert ball.held_up(card, scene) == set(range(60))
    flying = {f: (100.0 + 12 * f, 290.0, 7.0, True, None) for f in range(60)}
    assert not ball.held_up(flying, scene)


def test_ball_of_the_next_pitch():
    scene, _ = world({1: (0, lambda f: 300), 2: (0, lambda f: 800)}, 1)
    scene.role[(2, 0)] = -1
    assert ball.next_pitch(scene, 0, 815, 395) and not ball.next_pitch(scene, 0, 310, 395)
    assert not ball.next_pitch(scene, 0, 800, 430)  # in front of them, so on our side
