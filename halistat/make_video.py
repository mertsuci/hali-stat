"""Cut every moment where the system places one player into a video. No actions, no ball.

    python make_video.py clip.mp4 --out results/clip --player ali --to player.mp4
    python make_video.py clip.mp4 --out results/clip --start 12:32 --to other.mp4 \
        --careful weights/sam2.1_hiera_small.pt

--player: the first click and 3 answers come from labels-NAME.json.
--start SECONDS:TRACK: one click, no questions.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

import bench
import budget
import careful
import linker

SHORT, PAD = 1.0, 0.5  # seconds: gaps merged and pieces dropped below, padding
EDGE = 3.0  # seconds: out of the picture and back again within this is one moment
CLOCK = 0  # match clock at the first frame of the video, seconds


def follow(args, match, clip, fps) -> linker.Player:
    out = Path(args.out)
    base = careful.known(out)
    match.seen = base
    if args.player:
        labels = json.loads((out / f"labels-{args.player}.json").read_text())
        grades, questions, player = budget.play(match, {int(k): v for k, v in labels.items()}, most=3)
        print(f"wrong {grades[-1]['wrong']:.1f}%, followed {grades[-1]['followed']:.1f}%, "
              f"asked at {[round(q / fps, 1) for q in questions]} s")
        return player
    seconds, track = args.start.split(":")
    frame, track = round(float(seconds) * fps), int(track)

    def solve():
        match.seen = match.seen | base
        player = linker.Player(match)
        if not player.tell(frame, track):
            raise SystemExit("The start is inside a crowd; pick a clearer one.")
        player.solve()
        return player

    if args.careful:
        cache = out / "appearance" / f"careful-{seconds}-{track}.json"
        careful.run(args.video, clip, match, Path(args.careful), [solve], cache, minutes=10)
    return solve()


def pieces(marked: dict, tracks_box, total: int, fps: float) -> list[list[int]]:
    """[first, last] frames to keep, from the frames where the player is placed."""
    runs: list = []
    edge = lambda f: linker.at_edge(tracks_box(f), 40)
    for frame in sorted(marked):
        gap = frame - runs[-1][1] - 1 if runs else 0
        if runs and (gap < SHORT * fps or gap < EDGE * fps and edge(runs[-1][1]) and edge(frame)):
            runs[-1][1] = frame
        else:
            runs.append([frame, frame])
    runs = [r for r in runs if r[1] - r[0] + 1 >= SHORT * fps]
    out: list = []
    for a, b in runs:
        # No padding on a side where the player is at the picture edge (walking in or out).
        inside = lambda f: tracks_box(f)[0] > 8 and tracks_box(f)[2] < 1272
        a2 = max(0, a - int(PAD * fps)) if inside(a) else a
        b2 = min(total - 1, b + int(PAD * fps)) if inside(b) else b
        if out and a2 <= out[-1][1] + 1:
            out[-1][1] = b2
        else:
            out.append([a2, b2])
    return out


def draw(image, box, frame: int, fps: float) -> None:
    if box is not None:
        x, y = int((box[0] + box[2]) / 2), max(14, int(box[1]) - 5)
        tip = np.array([[x, y], [x - 8, y - 13], [x + 8, y - 13]])
        cv2.fillPoly(image, [tip], (0, 230, 255), cv2.LINE_AA)
        cv2.polylines(image, [tip], True, (0, 0, 0), 1, cv2.LINE_AA)
    clock, video = CLOCK + int(frame / fps), int(frame / fps)
    text = f"mac {clock // 60}:{clock % 60:02d}  video {video // 60}:{video % 60:02d}"
    cv2.rectangle(image, (8, image.shape[0] - 38), (268, image.shape[0] - 8), (0, 0, 0), -1)
    cv2.putText(image, text, (16, image.shape[0] - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)


def sound(video: str, seconds: float):
    """The first `seconds` of audio as (channels, samples), or None."""
    with av.open(video) as source:
        if not source.streams.audio:
            return None, 0
        stream = source.streams.audio[0]
        resample = av.AudioResampler(format="fltp", layout="stereo", rate=stream.rate)
        parts, have = [], 0
        for frame in source.decode(stream):
            for f in resample.resample(frame):
                parts.append(f.to_ndarray())
                have += f.samples
            if have >= seconds * stream.rate:
                break
        return np.concatenate(parts, 1), stream.rate


def write(video: str, to: Path, keep: list, marked: dict, fps: float, mark=None) -> None:
    audio, rate = sound(video, (keep[-1][1] + 1) / fps)
    with av.open(str(to), "w") as target:
        picture = sound_out = None
        wanted = {f for a, b in keep for f in range(a, b + 1)}
        count = 0
        for number, image in bench.read_frames(video, 0, keep[-1][1] + 1):
            if picture is None:
                picture = target.add_stream("libx264", rate=Fraction(round(fps), 1))
                picture.height, picture.width = image.shape[:2]
                picture.pix_fmt = "yuv420p"
                picture.options = {"crf": "20", "preset": "medium"}
                if audio is not None:
                    sound_out = target.add_stream("aac", rate=rate, layout="stereo")
            if number not in wanted:
                continue
            if mark:  # another kind of marker, for example the ring around the ball
                mark(image, marked.get(number))
            draw(image, None if mark else marked.get(number), number, fps)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base = count, Fraction(1, round(fps))
            target.mux(picture.encode(frame))
            count += 1
        target.mux(picture.encode())
        if sound_out:
            joined = np.concatenate(
                [audio[:, round(a / fps * rate) : round((b + 1) / fps * rate)] for a, b in keep], 1
            ).astype(np.float32)
            for at in range(0, joined.shape[1], 1024):
                block = np.ascontiguousarray(joined[:, at : at + 1024])
                frame = av.AudioFrame.from_ndarray(block, format="fltp", layout="stereo")
                frame.sample_rate, frame.pts, frame.time_base = rate, at, Fraction(1, rate)
                target.mux(sound_out.encode(frame))
            target.mux(sound_out.encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video")
    parser.add_argument("--out", required=True)
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--player")
    who.add_argument("--start")
    parser.add_argument("--careful")
    parser.add_argument("--to", required=True)
    args = parser.parse_args()
    to = Path(args.to).expanduser()
    if to.exists():
        raise SystemExit(f"{to} exists; not overwriting.")
    out = Path(args.out)
    clip = json.loads((out / "clip.json").read_text())
    fps = clip["fps"]
    match = budget.build(args.video, out)
    player = follow(args, match, clip, fps)
    marked = {f: match.tracks[f][t] for f, t in player.shown().items()}

    def near(frame):  # the box at the nearest placed frame
        return marked[frame] if frame in marked else marked[min(marked, key=lambda f: abs(f - frame))]

    keep = pieces(marked, near, clip["count"], fps)
    write(args.video, to, keep, marked, fps)
    table, at = [], 0
    for a, b in keep:
        table.append(dict(out=round(at / fps, 2), source=[round(a / fps, 2), round((b + 1) / fps, 2)],
                          first=a, last=b, marked=sum(f in marked for f in range(a, b + 1))))
        at += b - a + 1
    (out / f"video-{to.stem}.json").write_text(json.dumps(table, indent=1))
    gaps = player.gaps(min(marked), clip["first"] + clip["count"] - 1)
    for g in gaps:
        g["seconds"] = [round(g["first"] / fps, 1), round((g["last"] + 1) / fps, 1)]
    (out / f"gaps-{to.stem}.json").write_text(json.dumps(gaps, indent=1))
    print("not shown: " + ", ".join(f"{g['seconds'][0]}-{g['seconds'][1]} {g['kind']}" for g in gaps))
    print(f"{to.name}: {at / fps:.1f} s, {len(keep)} pieces, marker on {sum(t['marked'] for t in table) / fps:.1f} s")
    for t in table:
        print(f"  at {t['out']:6.1f}  source {t['source'][0]:6.1f}-{t['source'][1]:6.1f}")


if __name__ == "__main__":
    main()
