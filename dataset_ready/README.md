# Reconstruction Dataset Ready

This folder is the handoff point before running reconstruction.

## Contents

- `frames/` should contain extracted images from the video dataset.
- `pose_manifest.csv` is the place to map each frame to a pose name or numeric pose values.
- `intrinsics.json` should point to the calibrated camera file used for reconstruction.

## Current state

- Video frames have already been extracted into `video_dataset/`.
- Camera calibration has already been completed and saved in `chessImages/camera_intrinsics.json`.
- The next missing piece is pose assignment for the extracted frames.

## What to do next

1. Copy or reference the chosen frames into `dataset_ready/frames/`.
2. Fill in `pose_manifest.csv` with the pose convention for each frame.
3. Reuse `chessImages/camera_intrinsics.json` as the intrinsics file.
4. Run the reconstruction pipeline on the pose-labeled frame set.
