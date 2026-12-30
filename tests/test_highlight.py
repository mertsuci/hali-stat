import highlight


def test_short_gaps_are_joined_and_short_pieces_dropped():
    frames = list(range(100, 200)) + list(range(220, 260)) + list(range(600, 610))
    assert highlight.pieces(frames, 1000, 30.0) == [[85, 274]]


def test_box_is_interpolated_but_not_across_a_gap():
    boxes = [[10, 0, 0, 10, 10], [12, 2, 0, 12, 10], [40, 0, 0, 10, 10]]
    keys = [b[0] for b in boxes]
    assert highlight.box_at(boxes, keys, 11) == [1, 0, 11, 10]
    assert highlight.box_at(boxes, keys, 20) is None
