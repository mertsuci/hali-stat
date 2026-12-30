"""Compare ready-made player detectors and trackers on one short match clip.

    python bench.py run   clip.mp4 --out results/clip
    python bench.py label clip.mp4 --out results/clip --player ali
    python bench.py score --out results/clip
    python bench.py render clip.mp4 --out results/clip --combo rfdetr-medium@2+botsort

A "combo" is DETECTOR@TILES+TRACKER. Frame numbers are always absolute frame
numbers of the source video, so labels stay valid across runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

import scoring

LOW_CONFIDENCE = 0.1  # trackers use weak boxes to survive occlusion
TILE_OVERLAP = 0.15  # fraction of frame width shared by neighbouring tiles
WEIGHTS_DIR = Path(__file__).parent / "weights"
YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/{}.onnx"


# --------------------------------------------------------------- detectors


class RFDETR:
    """RF-DETR Nano to Large: code and weights are Apache-2.0."""

    def __init__(self, size: str):
        import rfdetr

        self.model = getattr(rfdetr, f"RFDETR{size.capitalize()}")()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        found = self.model.predict(rgb, threshold=LOW_CONFIDENCE)
        keep = found.data["class_name"] == "person"
        return np.column_stack([found.xyxy[keep], found.confidence[keep]])


class YOLOX:
    """YOLOX ONNX export from an Apache-2.0 repository; see LICENSES.md."""

    def __init__(self, size: str):
        import onnxruntime

        path = WEIGHTS_DIR / f"yolox_{size}.onnx"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(YOLOX_URL.format(path.stem), partial)
            partial.rename(path)
        self.session = onnxruntime.InferenceSession(
            str(path), providers=onnxruntime.get_available_providers()
        )
        self.input = self.session.get_inputs()[0]
        self.size = self.input.shape[2]
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = self.size // stride
            ys, xs = np.mgrid[:n, :n]
            grids.append(np.column_stack([xs.ravel(), ys.ravel()]))
            strides.append(np.full((n * n, 1), stride))
        self.grid, self.stride = np.concatenate(grids), np.concatenate(strides)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        scale = self.size / max(image.shape[:2])
        resized = cv2.resize(image, None, fx=scale, fy=scale)[: self.size, : self.size]
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.session.run(None, {self.input.name: blob})[0][0]
        score = out[:, 4] * out[:, 5]  # objectness * person
        keep = score >= LOW_CONFIDENCE
        centre = (out[keep, :2] + self.grid[keep]) * self.stride[keep]
        half = np.exp(out[keep, 2:4]) * self.stride[keep] / 2
        boxes = np.column_stack([centre - half, centre + half]) / scale
        return nms(np.column_stack([boxes, score[keep]]))


def make_detector(name: str):
    family, size = name.split("-", 1)
    return {"rfdetr": RFDETR, "yolox": YOLOX}[family](size)


def nms(dets: np.ndarray, iou: float = 0.65) -> np.ndarray:
    if not len(dets):
        return dets.reshape(0, 5)
    xywh = np.column_stack([dets[:, :2], dets[:, 2:4] - dets[:, :2]])
    keep = cv2.dnn.NMSBoxes(xywh.tolist(), dets[:, 4].tolist(), 0.0, iou)
    return dets[np.asarray(keep).ravel()]


def detect_tiled(detector, frame: np.ndarray, tiles: int) -> np.ndarray:
    """Split the frame into side-by-side tiles so small players keep more pixels."""
    if tiles == 1:
        return detector(frame).reshape(-1, 5)
    width = frame.shape[1]
    margin = int(width * TILE_OVERLAP / 2)
    parts = []
    for i in range(tiles):
        left = max(0, width * i // tiles - margin)
        right = min(width, width * (i + 1) // tiles + margin)
        dets = detector(frame[:, left:right]).reshape(-1, 5)
        dets[:, [0, 2]] += left
        # A box cut by an inner edge is seen whole in the neighbouring tile.
        cut = ((left > 0) & (dets[:, 0] <= left + 2)) | (
            (right < width) & (dets[:, 2] >= right - 2)
        )
        parts.append(dets[~cut])
    return nms(np.concatenate(parts))


# ---------------------------------------------------------------- trackers

USES_FRAME = {"botsort", "ocsort"}  # camera-motion compensation reads the image


def make_tracker(name: str, fps: float, high: float):
    import trackers as t

    common = dict(frame_rate=fps, lost_track_buffer=60, high_conf_det_threshold=high)
    if name == "bytetrack":  # no camera-motion compensation: the control
        return t.ByteTrackTracker(track_activation_threshold=high, **common)
    if name == "botsort":
        return t.BoTSORTTracker(track_activation_threshold=high, enable_cmc=True, **common)
    if name == "ocsort":
        return t.OCSORTTracker(enable_cmc=True, **common)
    if name == "cbiou":  # enlarged boxes for fast, erratic motion
        return t.CBIoUTracker(track_activation_threshold=high, **common)
    raise SystemExit(f"Unknown tracker: {name}")


# ------------------------------------------------------------------- video


def open_video(path: str) -> tuple[cv2.VideoCapture, float]:
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    return capture, capture.get(cv2.CAP_PROP_FPS) or 25.0


def read_frames(path: str, first: int, count: int):
    """Yield (absolute frame number, image), decoding in order from `first`."""
    capture, _ = open_video(path)
    for _ in range(first):  # grab() is frame-exact; seeking is not for all codecs
        if not capture.grab():
            return
    for number in range(first, first + count):
        ok, frame = capture.read()
        if not ok:
            return
        yield number, frame


# ---------------------------------------------------------------- commands


def run(args) -> None:
    import supervision as sv

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _, fps = open_video(args.video)
    first, count = round(args.start * fps), round(args.seconds * fps)
    clip = {"video": Path(args.video).name, "fps": fps, "first": first, "count": count}
    clip_file = out / "clip.json"
    if clip_file.exists() and json.loads(clip_file.read_text()) != clip:
        raise SystemExit(f"{out} holds results for another clip; use a new --out folder.")
    clip_file.write_text(json.dumps(clip, indent=2))

    timings_file = out / "timings.json"
    timings = json.loads(timings_file.read_text()) if timings_file.exists() else {}
    for detector_name in args.detectors.split(","):
        for tiles in map(int, args.tiles.split(",")):
            key = f"{detector_name}@{tiles}"
            cache = out / f"{key}.npz"
            if not cache.exists():
                detector = make_detector(detector_name)
                arrays, elapsed = {}, 0.0
                for number, frame in read_frames(args.video, first, count):
                    began = time.perf_counter()
                    arrays[str(number)] = detect_tiled(detector, frame, tiles)
                    if arrays.keys() != {str(first)}:  # first frame is warm-up
                        elapsed += time.perf_counter() - began
                np.savez_compressed(cache, **arrays)
                timings[key] = round(1000 * elapsed / max(1, len(arrays) - 1), 1)
                print(f"{key}: {len(arrays)} frames, {timings[key]} ms/frame")
            with np.load(cache) as data:
                detections = {int(k): data[k] for k in data.files}

            names = args.trackers.split(",")
            active = {n: make_tracker(n, fps, args.high) for n in names}
            rows, spent = {n: [] for n in names}, dict.fromkeys(names, 0.0)
            for number, frame in read_frames(args.video, first, count):
                dets = detections[number]
                for name, tracker in active.items():
                    boxes = sv.Detections(
                        xyxy=dets[:, :4].astype(np.float32),
                        confidence=dets[:, 4].astype(np.float32),
                        class_id=np.zeros(len(dets), dtype=int),
                    )
                    began = time.perf_counter()
                    tracked = tracker.update(boxes, frame if name in USES_FRAME else None)
                    spent[name] += time.perf_counter() - began
                    for box, track in zip(tracked.xyxy, tracked.tracker_id):
                        if track >= 0:
                            rows[name].append([number, int(track), *np.round(box, 1).tolist()])
            for name in names:
                combo = f"{key}+{name}"
                with open(out / f"{combo}.csv", "w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["frame", "track", "x1", "y1", "x2", "y2"])
                    writer.writerows(rows[name])
                timings[combo] = round(1000 * spent[name] / len(detections), 1)
                print(f"{combo}: {len({r[1] for r in rows[name]})} track ids")
            timings_file.write_text(json.dumps(timings, indent=2))


def label(args) -> None:
    out = Path(args.out)
    clip = json.loads((out / "clip.json").read_text())
    if clip["video"] != Path(args.video).name:
        raise SystemExit(f"{out} was made from {clip['video']}, not this video.")
    path = out / f"labels-{args.player}.json"
    labels = {int(k): v for k, v in json.loads(path.read_text()).items()} if path.exists() else {}
    step = max(1, round(args.every * clip["fps"]))
    window, clicked = "label", []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((x, y))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    print("click = player | n = not visible | u = unsure, skip | q = save and quit")
    for number, frame in read_frames(args.video, clip["first"], clip["count"]):
        scale = min(1.0, args.width / frame.shape[1])
        view = cv2.resize(frame, None, fx=scale, fy=scale)
        if (number - clip["first"]) % step or number in labels:
            cv2.imshow(window, view)
            cv2.waitKey(args.delay)
            continue
        cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (0, 255, 255), 6)
        cv2.imshow(window, view)
        clicked.clear()
        while True:
            pressed = cv2.waitKey(20) & 0xFF
            if clicked:
                labels[number] = [round(clicked[0][0] / scale, 1), round(clicked[0][1] / scale, 1)]
            elif pressed == ord("n"):
                labels[number] = None
            elif pressed == ord("q"):
                cv2.destroyAllWindows()
                return
            elif pressed != ord("u"):
                continue
            path.write_text(json.dumps(labels))
            break
    cv2.destroyAllWindows()


def score(args) -> None:
    out = Path(args.out)
    timings = json.loads((out / "timings.json").read_text())
    label_files = sorted(out.glob("labels-*.json"))
    if not label_files:
        raise SystemExit("No labels yet. Run the label command first.")
    results = []
    for tracks_file in sorted(out.glob("*+*.csv")):
        combo = tracks_file.stem
        tracks = scoring.load_tracks(tracks_file)
        parts = []
        for path in label_files:
            labels = {int(k): v for k, v in json.loads(path.read_text()).items()}
            parts.append(scoring.score_player(tracks, labels))
        total = scoring.combine(parts)
        total["ms_per_frame"] = round(timings[combo.split("+")[0]] + timings[combo], 1)
        results.append({"combo": combo, **total})
    results.sort(key=lambda r: (r["wrong_pct"], r["clicks"], -r["found_pct"]))
    columns = list(results[0])
    lines = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    lines += ["| " + " | ".join(str(r[c]) for c in columns) + " |" for r in results]
    report = f"Labelled players: {len(label_files)}\n\n" + "\n".join(lines) + "\n"
    (out / "scores.md").write_text(report)
    print(report)


def render(args) -> None:
    out = Path(args.out)
    clip = json.loads((out / "clip.json").read_text())
    tracks = scoring.load_tracks(out / f"{args.combo}.csv")
    target = out / f"{args.combo}.mp4"
    writer = None
    for number, frame in read_frames(args.video, clip["first"], clip["count"]):
        if writer is None:
            size = (frame.shape[1], frame.shape[0])
            writer = cv2.VideoWriter(
                str(target), cv2.VideoWriter_fourcc(*"mp4v"), clip["fps"], size
            )
        for track, (x1, y1, x2, y2) in tracks.get(number, {}).items():
            hue = np.uint8([[[track * 47 % 180, 220, 255]]])
            colour = cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0].tolist()
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), colour, 2)
            cv2.putText(
                frame, str(track), (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2
            )
        writer.write(frame)
    if writer is None:
        raise SystemExit("No frames to render.")
    writer.release()
    print(target)


def events(args) -> None:
    import mark

    table = json.loads((Path(__file__).parent / "data" / "sections.json").read_text())
    known = {s["name"]: s for s in table["development"] + table["test"]}
    if args.section not in known:
        raise SystemExit(f"Sections: {', '.join(known)}")
    section = known[args.section]
    marks = mark.Marks(Path(args.out) / f"events-{args.section}.json", section["start"], section["end"])
    if marks.at >= marks.end:
        raise SystemExit(f"{args.section} is finished ({len(marks.events)} events).")
    print(mark.HELP)
    mark.play(args.video, marks, args.width, not args.silent)
    print(f"{len(marks.events)} events saved in {marks.path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("run", help="detect and track with every combination")
    p.add_argument("video")
    p.add_argument("--start", type=float, default=0, help="seconds into the video")
    p.add_argument("--seconds", type=float, default=150)
    p.add_argument("--detectors", default="rfdetr-medium,rfdetr-large,yolox-m")
    p.add_argument("--tiles", default="1,2")
    p.add_argument("--trackers", default="bytetrack,botsort,ocsort,cbiou")
    p.add_argument("--high", type=float, default=0.5, help="score of a confident detection")
    p.set_defaults(function=run)

    p = commands.add_parser("label", help="click one player about once per second")
    p.add_argument("video")
    p.add_argument("--player", required=True)
    p.add_argument("--every", type=float, default=1.0, help="seconds between labels")
    p.add_argument("--delay", type=int, default=15, help="ms per frame between labels")
    p.add_argument("--width", type=int, default=1600, help="maximum window width")
    p.set_defaults(function=label)

    p = commands.add_parser("score", help="print the comparison table")
    p.set_defaults(function=score)

    p = commands.add_parser("render", help="write a video with boxes and track ids")
    p.add_argument("video")
    p.add_argument("--combo", required=True)
    p.set_defaults(function=render)

    p = commands.add_parser("events", help="watch a section and press a key when something happens")
    p.add_argument("video")
    p.add_argument("--section", required=True, help="name in data/sections.json")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--silent", action="store_true")
    p.set_defaults(function=events)

    for p in commands.choices.values():
        p.add_argument("--out", required=p is not commands.choices["events"], default="results/mac")
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
