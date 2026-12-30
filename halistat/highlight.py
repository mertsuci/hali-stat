"""Cut every stored moment of one player into a video, with a marker above them."""

from __future__ import annotations

from bisect import bisect_left
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

SHORT, PAD = 1.0, 0.5  # seconds: gaps merged and pieces dropped below, padding
GREEN = (80, 255, 170)


def pieces(frames: list[int], total: int, fps: float) -> list[list[int]]:
    """[first, last] frame ranges to keep, from the frames where the player is placed."""
    runs: list = []
    for f in sorted(frames):
        if runs and f - runs[-1][1] <= SHORT * fps:
            runs[-1][1] = f
        else:
            runs.append([f, f])
    out: list = []
    for a, b in runs:
        if b - a + 1 < SHORT * fps:
            continue
        a, b = max(0, a - int(PAD * fps)), min(total - 1, b + int(PAD * fps))
        if out and a <= out[-1][1] + 1:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def box_at(boxes: list, keys: list, f: int):
    """The player's box at frame f, interpolated between stored ones; None in a gap."""
    i = bisect_left(keys, f)
    if i < len(keys) and keys[i] == f:
        return boxes[i][1:]
    if 0 < i < len(keys) and keys[i] - keys[i - 1] <= 6:
        t = (f - keys[i - 1]) / (keys[i] - keys[i - 1])
        return [a + t * (b - a) for a, b in zip(boxes[i - 1][1:], boxes[i][1:])]
    return None


def render(video: Path, player: dict, total: int, to: Path) -> float:
    """Write the player's video; return its length in seconds."""
    boxes = player["boxes"]
    keys = [b[0] for b in boxes]
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    keep = pieces(keys, total, fps)
    if not keep:
        raise ValueError("Bu oyuncu için yeterli görüntü yok.")
    wanted = {f for a, b in keep for f in range(a, b + 1)}
    part = to.with_suffix(".part.mp4")
    with av.open(str(part), "w") as target:
        stream = None
        written = 0
        for number in range(keep[-1][1] + 1):
            ok, image = capture.read()
            if not ok:
                break
            if number not in wanted:
                continue
            if stream is None:
                stream = target.add_stream("libx264", rate=Fraction(round(fps), 1))
                stream.width, stream.height = image.shape[1] // 2 * 2, image.shape[0] // 2 * 2
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf": "22", "preset": "veryfast"}
            box = box_at(boxes, keys, number)
            if box:
                x, y = int((box[0] + box[2]) / 2), max(16, int(box[1]) - 4)
                tip = np.array([[x, y], [x - 9, y - 14], [x + 9, y - 14]])
                cv2.fillPoly(image, [tip], GREEN, cv2.LINE_AA)
                cv2.polylines(image, [tip], True, (0, 0, 0), 1, cv2.LINE_AA)
            frame = av.VideoFrame.from_ndarray(image[: stream.height, : stream.width], format="bgr24")
            frame.pts, frame.time_base = written, Fraction(1, round(fps))
            target.mux(stream.encode(frame))
            written += 1
        target.mux(stream.encode())
    part.replace(to)
    return written / fps
