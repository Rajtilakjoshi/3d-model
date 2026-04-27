from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VideoExtractionResult:
    output_directory: Path
    frames_written: int


def extract_frames_from_video(
    video_path: str | Path,
    output_directory: str | Path,
    prefix: str = "frame",
    start_index: int = 0,
    every_n_frames: int = 1,
    image_format: str = "jpg",
    max_frames: int | None = None,
) -> VideoExtractionResult:
    cv2 = __import__("cv2")

    video_path = Path(video_path)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    if every_n_frames < 1:
        raise ValueError("every_n_frames must be at least 1")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"could not open video file: {video_path}")

    frame_index = 0
    written = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            if frame_index % every_n_frames == 0:
                output_name = f"{prefix}_{start_index + written:04d}.{image_format.lstrip('.')}"
                output_path = output_directory / output_name
                if not cv2.imwrite(str(output_path), frame):
                    raise ValueError(f"failed to write frame to {output_path}")
                written += 1
                if max_frames is not None and written >= max_frames:
                    break

            frame_index += 1
    finally:
        capture.release()

    return VideoExtractionResult(output_directory=output_directory, frames_written=written)