"""One small made-up scene per situation that lost or confused a player before."""

import cv2
import numpy as np

import linker
import make_video
import pitch
import stability
from test_linker import MATE, ME, OTHERS, REF, path, still, world

rng = np.random.default_rng(0)


def strangers(first, last, every=8, length=12):
    """Short pieces of all kinds of people who are not the player."""
    out = []
    for n, f in enumerate(range(first, last, every)):
        v = rng.normal(size=64)
        v[0] = 0
        out.append((100 + n, v / np.linalg.norm(v), f, min(last, f + length), still(200 + 37 * n % 900)))
    return out


# --- losing the player and finding them again


def test_long_absence_among_many_strangers_then_return():
    spans = [(1, ME, 0, 60, still(1200)), *strangers(60, 1500), (6, ME, 1200, 1500, still(600)), *OTHERS]
    m = world(spans, frames=1500)
    shown = path(m, [(10, 1)]).shown()
    assert shown[1300] == 6
    assert not any(60 <= f < 1200 for f in shown)


def test_nobody_is_chosen_when_the_player_does_not_return():
    m = world([(1, ME, 0, 60, still(1200)), *strangers(60, 1500), *OTHERS], frames=1500)
    assert max(path(m, [(10, 1)]).shown()) < 60


def test_a_clicked_stranger_does_not_teach_beyond_the_click():
    # MATE follows directly on my track id: it must not become part of my look
    m = world([(1, ME, 0, 60, still(100)), (2, MATE, 70, 200, still(110)), *OTHERS])
    player = path(m, [(10, 1)])
    vector, _ = player.known(player.likely)
    assert vector @ ME / np.linalg.norm(vector) > 0.99


def test_somebody_seen_beside_me_is_a_rival_later():
    near = ME * 0.8 + MATE * 0.6  # a team mate in the same kit
    spans = [(1, ME, 0, 100, still(100)), (2, near, 0, 100, still(500)),
             (3, near, 200, 300, still(700)), *OTHERS]
    m = world(spans)
    chance = lambda use: path(m, [(10, 1)], use).likely[
        next(k for k, p in enumerate(m.pieces) if p.track == 3)]
    assert chance(linker.Use()) < 0.5 * chance(linker.Use(others=False))


# --- never silent


def test_two_lookalikes_give_a_question_with_boxes():
    spans = [(1, ME, 0, 60, still(1230)), (5, ME, 170, 300, still(300)),
             (6, ME, 170, 300, still(600)), *OTHERS]
    gaps = path(world(spans), [(10, 1)]).gaps(0, 299)
    ask = [g for g in gaps if g["kind"] == "unclear"]
    assert len(ask) == 1 and 170 <= ask[0]["question"]["frame"] < 300
    assert {5, 6} <= {c["track"] for c in ask[0]["question"]["candidates"]}


def test_every_missing_stretch_is_reported_with_its_kind():
    walk = lambda f: 700 + 10 * f  # reaches the right edge at frame 54
    gone = path(world([(1, ME, 0, 55, walk), *OTHERS]), [(10, 1)]).gaps(0, 299)
    lost = path(world([(1, ME, 0, 55, still(500)), *OTHERS]), [(10, 1)]).gaps(0, 299)
    assert [(g["kind"], g["first"], g["last"]) for g in gone][0][0] == "left"
    assert [g["kind"] for g in lost] == ["not found"]
    assert gone[0]["last"] == lost[0]["last"] == 299


# --- picture edge


def test_no_marker_on_the_last_sliver_at_the_edge():
    assert linker.sliver((0, 251, 7, 353)) and not linker.sliver((0, 251, 60, 353))
    assert not linker.sliver((500, 251, 507, 353))  # thin, but not at the edge


def test_short_step_over_the_edge_stays_one_moment():
    at_line = lambda f: (1240, 100, 1280, 200)
    middle = lambda f: (600, 100, 640, 200)
    marked = [*range(0, 60), *range(120, 180)]  # 2 s away
    assert len(make_video.pieces(dict.fromkeys(marked), at_line, 300, 30)) == 1
    assert len(make_video.pieces(dict.fromkeys(marked), middle, 300, 30)) == 2
    far = [*range(0, 60), *range(200, 260)]
    assert len(make_video.pieces(dict.fromkeys(far), at_line, 300, 30)) == 2


# --- crowd with the referee


def test_referee_keeps_the_track_id_after_overlap():
    # the tracker leaves id 1 on the referee and gives me a new id
    spans = [(1, ME, 0, 100, still(100)), (1, REF, 100, 300, still(105)),
             (4, ME, 108, 300, still(110)), (8, MATE, 0, 300, still(900)), (9, MATE, 0, 300, still(1100))]
    m = world(spans, crowd=[(1, 95, 112), (4, 108, 112)])
    m.odds = (-6.0, 12.0)
    shown = path(m, [(10, 1)]).shown()
    assert shown[250] == 4


# --- fast camera turns


def picture():
    big = cv2.GaussianBlur(rng.integers(0, 255, (900, 1400), np.uint8), (0, 0), 3)
    return cv2.normalize(big, None, 0, 255, cv2.NORM_MINMAX)


def test_camera_step_with_points_and_with_a_whole_picture_shift():
    big = picture()
    before, now = big[100:460, 200:840], big[100:460, 220:860]  # turned 20 half-size pixels
    points = cv2.goodFeaturesToTrack(before, 200, 0.01, 12)
    step, good = linker.camera_step(before, now, points)
    assert good and abs(step[0, 2] - 40) < 1
    now = big[100:460, 320:960]  # 120 half-size pixels; no usable points
    step, good = linker.camera_step(before, now, None)
    assert not good and abs(step[0, 2] - 240) < 8


def test_position_counts_less_across_a_blind_camera_turn():
    spans = [(1, ME, 0, 100, still(100)), (2, ME, 104, 300, still(220)), *OTHERS]
    m = world(spans)
    i, j = (next(k for k, p in enumerate(m.pieces) if p.track == t) for t in (1, 2))
    blind = linker.Match(m.tracks, m.pieces, m.plane, odds=m.odds,
                         unsure=np.isin(np.arange(300), range(100, 104)))
    assert blind.continuity(i, j) > m.continuity(i, j) + 1


# --- people beyond the pitch


def scene(line=False, fade=False):
    image = np.zeros((720, 1280, 3), np.uint8)
    image[:] = (50, 110, 70)  # grass
    if fade:
        image[:, :, 0] = np.linspace(110, 50, 720)[:, None]
    image[250:290] = (90, 80, 10) if not line else image[250:290]  # board
    if line:
        image[250:270] = 235
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)


def test_board_in_front_of_the_feet_means_beyond_the_pitch():
    behind, player, at_line = (600, 140, 640, 240), (600, 300, 640, 420), (600, 195, 640, 292)
    assert pitch.beyond(scene(), behind, []) is True
    assert pitch.beyond(scene(), player, []) is False
    assert pitch.beyond(scene(), at_line, []) is False
    assert pitch.beyond(scene(line=True), behind, []) is False  # only white paint
    assert pitch.beyond(scene(line=True, fade=True), player, []) is False  # paler far grass
    assert pitch.beyond(scene(), (600, 500, 640, 700), []) is None  # no ground to see


def test_a_lookalike_beyond_the_pitch_is_never_chosen():
    m = world([(1, ME, 0, 60, still(100)), (5, ME, 170, 300, still(300)), *OTHERS])
    assert path(m, [(10, 1)]).shown()[250] == 5
    votes = np.array([(f, 5, 1) for f in range(170, 300, 10)])
    m.outside = pitch.outside(m.pieces, votes)
    assert max(path(m, [(10, 1)]).shown()) < 60
    assert pitch.outside(m.pieces, votes[:2]) == set()  # two looks are not enough


# --- the check itself


def test_paths_are_compared_moment_by_moment():
    a, b = dict.fromkeys(range(100), 1), {**dict.fromkeys(range(50), 1), **dict.fromkeys(range(50, 60), 2)}
    r = stability.compare([a, b])
    assert (round(r["same"]), round(r["other"])) == (50, 10) and r["clash"] == list(range(50, 60))


def test_a_likely_piece_is_shown_even_if_the_best_single_path_misses_it():
    m = world([(1, ME, 0, 60, still(100)), (5, ME, 170, 300, still(300)), *OTHERS])
    player = path(m, [(10, 1)])
    player.path = player.path[:1]
    assert player.shown()[250] == 5
