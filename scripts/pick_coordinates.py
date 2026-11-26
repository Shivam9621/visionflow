"""Interactive OpenCV mouse callback tool to pick coordinates for counting lines and polygon zones."""

from __future__ import annotations

import argparse
import sys
from typing import Any

import cv2


def main(argv: list[str] | None = None) -> int:
    """Run interactive coordinate picker GUI."""
    parser = argparse.ArgumentParser(
        description="Pick coordinates for VisionFlow lines and polygon zones by clicking on a video frame"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="data/sample.mp4",
        help="Input video path or camera device index (0)",
    )
    args = parser.parse_args(argv)

    source_input = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source_input)
    if not cap.isOpened():
        print(f"Error: Unable to open source {args.source}")
        return 1

    ret, original_frame = cap.read()
    cap.release()

    if not ret or original_frame is None:
        print("Error: Could not read a valid frame from the video source.")
        return 1

    points: list[tuple[int, int]] = []
    mode = "line"  # "line" or "polygon"
    window_name = "VisionFlow Coordinate Picker - Press 'l' for Line, 'p' for Polygon, 'r' to reset, 'q' to finish"

    def mouse_callback(event: int, x: int, y: int, flags: int, param: Any) -> None:
        nonlocal points
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            print(f"Added point: ({x}, {y})")

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("\n" + "=" * 60)
    print("VISIONFLOW COORDINATE PICKER")
    print("=" * 60)
    print("Controls:")
    print("  - Left click: Add coordinate point")
    print("  - 'l': Switch to Line mode (2 points: start, end)")
    print("  - 'p': Switch to Polygon mode (arbitrary vertices)")
    print("  - 'r': Reset current points")
    print("  - 'q' / ESC: Finish and output YAML config")
    print("=" * 60 + "\n")

    while True:
        display = original_frame.copy()

        # Draw lines/polygons
        if len(points) > 0:
            for pt in points:
                cv2.circle(display, pt, 5, (0, 0, 255), -1)

            for i in range(len(points) - 1):
                cv2.line(display, points[i], points[i + 1], (0, 255, 0), 2)

            if mode == "polygon" and len(points) >= 3:
                cv2.line(display, points[-1], points[0], (255, 200, 0), 1)

        # Draw instructions banner
        header = (
            f"Mode: {mode.upper()} | Points: {len(points)} | [l]=Line [p]=Poly [r]=Reset [q]=Done"
        )
        cv2.putText(
            display,
            header,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )

        cv2.imshow(window_name, display)
        key = cv2.waitKey(20) & 0xFF

        if key in (ord("q"), 27):
            break
        elif key == ord("r"):
            points.clear()
            print("Points reset.")
        elif key == ord("l"):
            mode = "line"
            points.clear()
            print("Switched to Line mode.")
        elif key == ord("p"):
            mode = "polygon"
            points.clear()
            print("Switched to Polygon mode.")

    cv2.destroyAllWindows()

    print("\n" + "=" * 60)
    print("GENERATED CONFIGURATION SNIPPET:")
    print("=" * 60)
    if mode == "line":
        if len(points) >= 2:
            print("analytics:")
            print("  line_counter:")
            print("    enabled: true")
            print(f"    start_point: [{points[0][0]}, {points[0][1]}]")
            print(f"    end_point: [{points[1][0]}, {points[1][1]}]")
        else:
            print("Error: Line mode requires at least 2 points.")
    else:
        if len(points) >= 3:
            print("analytics:")
            print("  zones:")
            print("    - name: 'custom_zone'")
            print("      polygon:")
            for pt in points:
                print(f"        - [{pt[0]}, {pt[1]}]")
            print("      alert_cooldown_sec: 5.0")
            print("      min_dwell_time_sec: 2.0")
        else:
            print("Error: Polygon mode requires at least 3 points.")
    print("=" * 60 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
