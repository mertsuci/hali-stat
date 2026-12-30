"""Learn what tells the people of this one match apart, without any labels.

Each saved box is looked at enlarged by RF-DETR's image backbone (Apache-2.0,
already on disk) in six horizontal stripes, next to the colours per body part.
A small linear layer is then trained on the clip itself: a track piece without
overlap is one person, and people visible at the same moment are different.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import bench

EVERY, MIN_HEIGHT, SIZE = 10, 60, (192, 384)


def careful_look(video: str, clip: dict, tracks: dict, samples: dict, cache: Path):
    """Rows of `samples` that were looked at, and their features."""
    if not cache.exists():
        import rfdetr
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        net = rfdetr.RFDETRMedium().model.model.backbone[0].encoder.to(device).eval()
        mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        spread = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

        def features(crops):
            x = torch.from_numpy(np.stack(crops)[..., ::-1].copy()).to(device)
            with torch.inference_mode():
                maps = net((x.permute(0, 3, 1, 2).float() / 255 - mean) / spread)
                stripes = [
                    torch.nn.functional.normalize(s.mean((2, 3)), dim=1)
                    for m in (maps[1], maps[-1]) for s in m.tensor_split(6, 2)
                ]
                return torch.cat(stripes, 1).half().cpu().numpy()

        keep = np.flatnonzero(
            (samples["frame"] % EVERY == 0) & (samples["height"] >= MIN_HEIGHT) & ~samples["edge"]
        )
        by_frame: dict = {}
        for i in keep:
            by_frame.setdefault(int(samples["frame"][i]), []).append(i)
        rows, crops, out = [], [], []
        for number, image in bench.read_frames(video, clip["first"], clip["count"]):
            for i in by_frame.get(number, []):
                x1, y1, x2, y2 = tracks[number][int(samples["track"][i])]
                crop = image[max(0, int(y1)) : int(y2), max(0, int(x1)) : int(x2)]
                crops.append(cv2.resize(crop, SIZE, interpolation=cv2.INTER_CUBIC))
                rows.append(i)
                if len(crops) == 64:
                    out.append(features(crops))
                    crops = []
        if crops:
            out.append(features(crops))
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, rows=np.array(rows), V=np.concatenate(out))
    with np.load(cache) as data:
        return data["rows"], data["V"]


def inputs(deep: np.ndarray, parts: np.ndarray) -> np.ndarray:
    import torch

    torch.manual_seed(0)
    deep = deep.astype(np.float32)
    deep = (deep - deep.mean(0)) / (deep.std(0) + 1e-3)
    size = min(256, *deep.shape)
    u, s, _ = torch.pca_lowrank(torch.from_numpy(deep), size, niter=3)
    deep = (u * s).numpy()
    colour = np.sqrt(parts).reshape(len(parts), -1)
    colour = (colour - colour.mean(0)) / colour.std()
    return np.hstack([deep / deep.std(), colour]).astype(np.float32)


def learn(x: np.ndarray, frame: np.ndarray, piece: np.ndarray, use=None, steps=500) -> np.ndarray:
    """Unit vectors in which one person's samples are close. `piece` -1 = unknown.

    `use` limits training to some pieces, so the others can check the result.
    """
    import torch

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    rows = {
        p: np.flatnonzero(piece == p) for p in np.unique(piece)
        if p >= 0 and (use is None or p in use) and (piece == p).sum() >= 4
    }
    span = {p: (frame[r].min(), frame[r].max()) for p, r in rows.items()}
    moments = [
        who for f in np.unique(frame)
        if len(who := [p for p, (a, b) in span.items() if a <= f <= b]) >= 3
    ]
    data = torch.from_numpy(x)
    layer = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(x.shape[1], 64))
    optimiser = torch.optim.AdamW(layer.parameters(), 1e-3, weight_decay=0.05)
    unit = torch.nn.functional.normalize
    for _ in range(steps if moments else 0):
        loss = 0
        for m in rng.choice(len(moments), 4):
            first, second = [], []
            for p in moments[m]:
                one = rng.choice(rows[p])
                far = rows[p][np.argsort(-abs(frame[rows[p]] - frame[one]))]
                first.append(one)
                second.append(rng.choice(far[: len(far) // 2]))
            alike = unit(layer(data[first]), dim=1) @ unit(layer(data[second]), dim=1).T
            loss = loss + torch.nn.functional.cross_entropy(alike / 0.1, torch.arange(len(first)))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    layer.eval()
    with torch.no_grad():
        return unit(layer(data), dim=1).numpy()
