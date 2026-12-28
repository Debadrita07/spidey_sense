# Spidey_sense

Cast spider webs over your windows in your Mac with your hand, and pull them away into the Dock. A webcam tracks one hand: point to aim, pinch to select, open your fist to cast a web, and close it to send the window away.

![Webs spreading over windows, which then minimise to the Dock](demo.gif)

[Watch the video](demo.mp4). The desktop behind the windows is blurred for privacy.

## Gestures

| Gesture | Action |
| --- | --- |
| Point with your index finger | Move the cursor, with a red sight |
| Pinch thumb and index finger | Click, and select that window |
| Make a fist, then open your hand | Cast a web over the selected window |
| Close your fist | Minimise the window to the Dock |
| Pinch over a Dock icon | Open it; the sight snaps to the nearest icon |
| Drop your hand out of view | Let go, and leave the window open |

Pinches are real clicks, so a pinch on a link or button presses it.

## How it works

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) finds 21 points on the hand in every webcam frame.
- Gestures compare distances within the hand, so they work at different angles and distances from the camera.
- The cursor freezes during a pinch or fist, so a click lands where you aimed. Fists and pinches must be held briefly, which filters out misreads.
- The webs are drawn on a transparent, click-through window above everything else, using PyObjC.
- Each web is generated from scratch and modelled on real orb-weaver webs: a frame, uneven spokes, and one long spiral that sags between them, with a few broken strands and dewdrops.
- Windows are minimised and Dock icons opened through macOS System Events.

## Run it

Written for macOS. Python 3 and a webcam are required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python silkcast.py
```

| Option | Effect |
| --- | --- |
| `--close` | Really close windows instead of minimising them |
| `--camera 1` | Use another camera, if the first is your iPhone |

The hand-tracking model (about 8 MB) downloads on the first run. macOS will ask to allow Camera, Accessibility and Automation (System Events) access for Terminal.

Stop with **Ctrl+C** in Terminal. The Terminal app running it can be clicked but not webbed. The web covers the main display only.

Settings for the web's density and color, cursor steadiness and hand area are at the top of `silkcast.py`.

## Related

Grew out of my [hand-gesture ceiling reader](https://github.com/Debadrita07/hand-gesture-ceiling-reader).
