# Halı Stat

Computer vision for amateur five-a-side football (*halı saha*): pick a player in a
match video and get a video of only their moments, with no shirt-number reading and
no special cameras.

![A player's highlight video](docs/highlight.gif)

| Match view | Match statistics | Player profile |
| --- | --- | --- |
| ![Match view](docs/match.jpg) | ![Statistics](docs/stats.jpg) | ![Profile](docs/profile.jpg) |

The interface is in Turkish. Faces in the demo footage are blurred and the sound is removed.

## Run the demo

Needs Python 3.11 or newer. The demo uses a clip that is already analysed, so no
model download and no GPU.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy opencv-python av
python app/server.py
```

Open http://127.0.0.1:8000, choose a player and press **Highlight videosu oluştur**.

To analyse your own clip (up to 3 minutes) from the **Klip yükle** page, install
everything with `pip install -r requirements.txt`. The detector weights are
downloaded on first use. Developed on an Apple Silicon Mac.

## How it works

1. **Detect** people in every frame with RF-DETR (`halistat/bench.py`).
2. **Track** them with ByteTrack. Tracks break whenever players cross or leave the picture.
3. **Describe** each track piece by appearance: colours of hair, shirt, shorts, legs and
   shoes, plus features learned from the clip itself (`appearance.py`, `look.py`).
4. **Link** all pieces at once (`linker.py`), using continuity, appearance and elimination:
   if someone is visibly here, they are not also over there. Camera motion is compensated,
   and people beyond the pitch are ignored (`pitch.py`). When unsure it shows nothing
   rather than the wrong person.
5. **Cut** the moments of the chosen player into a video (`highlight.py`).

For the demo match there is also a ball and event layer: the ball path is solved with
motion rules (`ball.py`), and a probabilistic model of who has the ball tells passes,
losses, stoppages and goals, each with a confidence (`play.py`).

## What the analysis measures, and how well

Measured by the pipeline: where each player is, how long they are visible, and on the
demo match, possession, passes, ball losses, stoppages and goals. The player profile
and league table screens are interface design for where the product is going; the
analysis does not produce the figures shown there.

Honest limits:

- Everything was developed on **one match**. It has not been validated on a second one,
  so treat the numbers below as development results.
- In a hand-labelled 3 minute test, one click and three corrections followed two players
  for 75-88% of the moments they were visible, with 0% wrong-person moments. Both players
  were used during development. The web app asks no correction questions.
- Crowded moments and players in identical kit are where paths are lost.
- Events are the weakest part. On minutes that were not used for tuning, roughly a third
  of the events counted by eye were found, and some reported ones were wrong. Passes that
  are reported are mostly right, ball losses often are not, and shots are essentially
  never detected.
- The ball and event layer needs per-pitch preparation (goal positions), so uploaded
  clips get player tracking and highlights only.
- No distance, speed or heatmap: that needs the pitch to be mapped to real coordinates.

## Project layout

```
app/          local web server and interface (standard library + plain JavaScript)
halistat/     detection, tracking, linking, ball and events, highlight cutting
demo/         the analysed, anonymised clip
tests/        unit tests (pip install pytest; python -m pytest tests)
```

## Licences

Code: MIT. RF-DETR (Nano to Large), ByteTrack via `trackers` and the optional SAM 2.1
are Apache-2.0; no AGPL components are used.
