# Hand Mouse for macOS

Control the pointer with MediaPipe hand tracking, ZeroMQ and Quartz. Camera frames stay on the Mac.

## Setup

Tested on Apple Silicon with Python 3.12 and uv.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
./Start.command
```

Allow Camera and Accessibility for Terminal in System Settings → Privacy & Security. Accessibility lets other programs launched from Terminal control the Mac too. With permissions enabled, the app starts in LIVE mode. Press Space in the preview to switch to window-only mode. Press Q to quit.

## Gestures

Open your palm to start. Move your hand out of view to release held buttons and stop tracking.

| Gesture | Action |
| --- | --- |
| Open palm | Move pointer |
| Ring finger to thumb | Left click, hold to drag |
| Index finger to thumb | Double click |
| Middle finger to thumb | Right click |
| Fist or index and middle fingers touching thumb | Move vertically to scroll |

Run `.venv/bin/python test_mouse.py` for simulated gestures. Run `./NativeTest.command` for the AppKit test.

The bundled [MediaPipe Hand Landmarker model](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) is from Google.
