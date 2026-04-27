# Photogrammetry Reconstruction Pipeline

This repository implements a complete photogrammetric reconstruction system that recovers 3D geometry from 2D images using camera calibration, feature matching, triangulation, pose estimation, and optional bundle adjustment.

## Features

- Camera calibration from chessboard images
- Video frame extraction
- Dataset preparation with pose manifests
- Pose estimation from frame-to-frame geometry
- Sparse reconstruction with triangulation
- Bundle adjustment for point refinement
- 3D point cloud export (CSV, NPY formats)

## Setup

Install dependencies and the project in editable mode:

```bash
pip install -e .
```

## Usage

### 1. Camera Calibration

Calibrate from chessboard images:

```bash
photogrammetry calibrate-from-chessboard chessImages/ --output intrinsics.json
```

### 2. Video to Dataset

Extract frames from video:

```bash
photogrammetry extract-video video.mp4 dataset_frames/ --prefix frame
```

### 3. Prepare Dataset

Stage dataset with intrinsics:

```bash
photogrammetry prepare-dataset dataset_frames/ dataset_ready/ --intrinsics-source intrinsics.json
```

### 4. Fill or Estimate Poses

Fill with synthetic poses:

```bash
photogrammetry fill-poses dataset_ready/pose_manifest.csv --model linear
```

Or estimate from images:

```bash
photogrammetry estimate-poses dataset_ready/frames/ --intrinsics-json dataset_ready/intrinsics.json --output-manifest dataset_ready/pose_manifest_estimated.csv
```

### 5. Reconstruct Sparse Point Cloud

Run reconstruction with estimated poses:

```bash
photogrammetry reconstruct dataset_ready/frames_pose_estimated/*.jpg --intrinsics-json dataset_ready/intrinsics.json --bundle-adjust --output-sparse-csv sparse_points.csv --output-sparse-npy sparse_points.npy --output-ply sparse_points.ply
```

## Output Formats

- **CSV**: Text file with x,y,z columns (human-readable)
- **NPY**: Binary NumPy array (efficient for loading in Python)
- **PLY**: Standard point cloud format with RGB colors for visualization in Meshlab, CloudCompare, etc.

## Current Status

- Sparse reconstruction: ✅ Complete
- Bundle adjustment: ✅ Implemented
- Dense reconstruction: Not implemented (requires Open3D or alternative)
- Mesh generation: Not implemented (Open3D unavailable in Python 3.14)

## Layout

- `src/photogrammetry/` contains the pipeline code.
- `tests/` contains unit tests.
- `dataset_ready/` example prepared dataset.
# 3d-model
