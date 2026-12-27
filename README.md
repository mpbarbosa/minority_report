# minority_report

Interface to execute actions by hand-movement tracking.

## Usage

Run the default self-check mode:

```bash
poetry install
poetry run python src/hand_tracking.py
```

Start live webcam tracking after installing the optional dependencies:

```bash
poetry add opencv-python mediapipe
poetry run python src/hand_tracking.py track
```
