import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def slide_video(tmp_path: Path) -> Path:
    """A 12-second silent video with three distinct 'slides'."""
    path = tmp_path / "slides.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(120):
        slide = i // 40
        frame = np.full((240, 320, 3), (40 + slide * 80, 30, 200 - slide * 70), np.uint8)
        cv2.putText(frame, f"Slide {slide + 1}", (60, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        writer.write(frame)
    writer.release()
    return path
