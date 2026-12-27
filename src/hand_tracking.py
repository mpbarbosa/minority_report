"""Hand-tracking demo with a safe default self-check mode.

Running the file without arguments performs an environment check so the script
is runnable even on machines without a camera or optional dependencies.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from enum import Enum
from importlib.util import find_spec
from typing import Iterable, Sequence


class Gesture(str, Enum):
    NONE = "none"
    OPEN_PALM = "open_palm"
    FIST = "fist"
    PINCH = "pinch"
    POINT = "point"
    THUMBS_UP = "thumbs_up"


@dataclass(frozen=True)
class LandmarkPoint:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class GestureThresholds:
    pinch_ratio: float = 0.22
    curled_ratio: float = 0.72
    extended_ratio: float = 1.55
    thumb_up_margin: float = 0.08


ACTION_BY_GESTURE = {
    Gesture.OPEN_PALM: "ready",
    Gesture.FIST: "pause",
    Gesture.PINCH: "select",
    Gesture.POINT: "next",
    Gesture.THUMBS_UP: "confirm",
}


WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20


def has_optional_dependencies() -> bool:
    return find_spec("cv2") is not None and find_spec("mediapipe") is not None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hand-tracking demo with gesture-to-action labels."
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser(
        "self-check",
        help="Check whether optional dependencies needed for live tracking exist.",
    )

    track_parser = subparsers.add_parser(
        "track",
        help="Start webcam hand tracking using OpenCV + MediaPipe.",
    )
    track_parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera index passed to cv2.VideoCapture.",
    )
    track_parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after N frames instead of running forever.",
    )
    track_parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.6,
        help="MediaPipe minimum detection confidence.",
    )
    track_parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.5,
        help="MediaPipe minimum tracking confidence.",
    )

    return parser


def dependencies_message() -> str:
    return (
        "Live tracking requires optional dependencies. Install them with:\n"
        "  poetry add opencv-python mediapipe"
    )


def self_check() -> int:
    print("minority_report hand-tracking self-check")
    if has_optional_dependencies():
        print("Optional dependencies found: cv2 and mediapipe are available.")
        print("Start tracking with: poetry run python src/hand_tracking.py track")
        return 0

    print("Optional dependencies missing.")
    print(dependencies_message())
    return 0


def distance(a: LandmarkPoint, b: LandmarkPoint) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def normalize_landmarks(raw_landmarks: Iterable[object]) -> list[LandmarkPoint]:
    return [
        LandmarkPoint(x=point.x, y=point.y, z=point.z)
        for point in raw_landmarks
    ]


def is_extended(
    tip: LandmarkPoint,
    pip: LandmarkPoint,
    mcp: LandmarkPoint,
    wrist: LandmarkPoint,
    thresholds: GestureThresholds,
) -> bool:
    tip_distance = distance(tip, wrist)
    pip_distance = distance(pip, wrist)
    mcp_distance = distance(mcp, wrist)
    return tip_distance > pip_distance and tip_distance > (
        mcp_distance * thresholds.extended_ratio
    )


def is_curled(
    tip: LandmarkPoint,
    pip: LandmarkPoint,
    mcp: LandmarkPoint,
    thresholds: GestureThresholds,
) -> bool:
    return distance(tip, mcp) < distance(pip, mcp) * thresholds.curled_ratio


def detect_gesture(
    landmarks: Sequence[LandmarkPoint],
    thresholds: GestureThresholds | None = None,
) -> Gesture:
    if len(landmarks) != 21:
        raise ValueError("Expected 21 hand landmarks.")

    thresholds = thresholds or GestureThresholds()
    wrist = landmarks[WRIST]

    palm_size = max(
        distance(landmarks[WRIST], landmarks[MIDDLE_MCP]),
        distance(landmarks[INDEX_MCP], landmarks[PINKY_MCP]),
        1e-6,
    )

    index_extended = is_extended(
        landmarks[INDEX_TIP],
        landmarks[INDEX_PIP],
        landmarks[INDEX_MCP],
        wrist,
        thresholds,
    )
    middle_extended = is_extended(
        landmarks[MIDDLE_TIP],
        landmarks[MIDDLE_PIP],
        landmarks[MIDDLE_MCP],
        wrist,
        thresholds,
    )
    ring_extended = is_extended(
        landmarks[RING_TIP],
        landmarks[RING_PIP],
        landmarks[RING_MCP],
        wrist,
        thresholds,
    )
    pinky_extended = is_extended(
        landmarks[PINKY_TIP],
        landmarks[PINKY_PIP],
        landmarks[PINKY_MCP],
        wrist,
        thresholds,
    )

    middle_curled = is_curled(
        landmarks[MIDDLE_TIP],
        landmarks[MIDDLE_PIP],
        landmarks[MIDDLE_MCP],
        thresholds,
    )
    ring_curled = is_curled(
        landmarks[RING_TIP],
        landmarks[RING_PIP],
        landmarks[RING_MCP],
        thresholds,
    )
    pinky_curled = is_curled(
        landmarks[PINKY_TIP],
        landmarks[PINKY_PIP],
        landmarks[PINKY_MCP],
        thresholds,
    )

    pinch_distance = distance(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / palm_size
    if pinch_distance < thresholds.pinch_ratio:
        return Gesture.PINCH

    if all((index_extended, middle_extended, ring_extended, pinky_extended)):
        return Gesture.OPEN_PALM

    if all((middle_curled, ring_curled, pinky_curled)) and index_extended:
        return Gesture.POINT

    if all(
        (
            is_curled(landmarks[INDEX_TIP], landmarks[INDEX_PIP], landmarks[INDEX_MCP], thresholds),
            middle_curled,
            ring_curled,
            pinky_curled,
        )
    ):
        thumb_tip = landmarks[THUMB_TIP]
        thumb_ip = landmarks[THUMB_IP]
        thumb_is_up = (
            thumb_tip.y < thumb_ip.y - thresholds.thumb_up_margin
            and thumb_tip.y < landmarks[INDEX_MCP].y
        )
        if thumb_is_up:
            return Gesture.THUMBS_UP
        return Gesture.FIST

    return Gesture.NONE


def run_tracking(args: argparse.Namespace) -> int:
    if not has_optional_dependencies():
        print(dependencies_message(), file=sys.stderr)
        return 1

    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        print(
            f"Unable to open camera index {args.camera_index}.",
            file=sys.stderr,
        )
        return 1

    hands = mp.solutions.hands.Hands(
        max_num_hands=1,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    drawing = mp.solutions.drawing_utils
    drawing_styles = mp.solutions.drawing_styles

    processed_frames = 0
    thresholds = GestureThresholds()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stream stopped unexpectedly.", file=sys.stderr)
                return 1

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb_frame)

            gesture = Gesture.NONE
            action = "idle"

            if result.multi_hand_landmarks:
                hand_landmarks = result.multi_hand_landmarks[0]
                landmarks = normalize_landmarks(hand_landmarks.landmark)
                gesture = detect_gesture(landmarks, thresholds)
                action = ACTION_BY_GESTURE.get(gesture, "idle")

                drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp.solutions.hands.HAND_CONNECTIONS,
                    drawing_styles.get_default_hand_landmarks_style(),
                    drawing_styles.get_default_hand_connections_style(),
                )

            cv2.putText(
                frame,
                f"gesture: {gesture.value}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"action: {action}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            cv2.imshow("minority_report", frame)
            processed_frames += 1

            if args.max_frames is not None and processed_frames >= args.max_frames:
                break

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in (None, "self-check"):
        return self_check()
    if args.command == "track":
        return run_tracking(args)

    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
