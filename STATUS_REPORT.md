# Photogrammetry Project Status Report

Date: 2026-04-25

## Current Snapshot

- Calibration status: Completed
- Dataset extraction status: Completed
- Pose manifest status: Estimated from frame-to-frame geometry (essential matrix)
- Sparse reconstruction status: Completed through 51 frames with bundle adjustment option
- Dense reconstruction status: Not started
- Bundle adjustment status: Implemented (refines 3D points via least_squares minimization of reprojection error)
- Unknown-pose robustness: Integrated PyCOLMAP (COLMAP SfM) to handle raw video sequences without known ground-truth poses or exact calibration.
- Mesh generation status: Not started in this environment

## Latest Run Results

Configuration used:

- Feature method: SIFT
- Matcher: FLANN
- Match ratio: 0.9
- Minimum match count: 8

Results by frame count:

| Frames | Expected Pairs | Processed Pairs | Pair Coverage | Total Matches | Sparse Points | Points per Pair |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 4 | 4 | 100.0% | 2099 | 744 | 186.00 |
| 10 | 9 | 9 | 100.0% | 5737 | 3168 | 352.00 |
| 20 | 19 | 19 | 100.0% | 18726 | 13560 | 713.68 |
| 30 | 29 | 29 | 100.0% | 26450 | 18230 | 628.62 |
| 51 | 50 | 50 | 100.0% | 35705 | 23826 | 476.52 |

Estimated-pose results (from `pose_manifest_estimated.csv`):

| Frames | Processed Pairs | Total Matches | Sparse Points |
|---|---:|---:|---:|
| 10 | 9 | 3417 | 3350 |
| 20 | 19 | 7936 | 6640 |
| 51 | 50 | 47 | 11560 | 6022 |

Bundle adjustment: Implemented using scipy.optimize.least_squares to minimize reprojection error. Poses fixed, points optimized. Added --bundle-adjust flag to reconstruct command. PLY export includes RGB colors from images.

## Milestones

- [x] Milestone 1: Camera calibration completed and intrinsics saved
- [x] Milestone 2: Video to frame dataset extraction completed
- [x] Milestone 3: Sparse reconstruction scales successfully from 5 to 51 frames
- [x] Milestone 4: Replace synthetic poses with estimated camera poses
- [x] Milestone 5: Add bundle adjustment for point refinement (scipy least_squares)
- [x] **Milestone 6: Robust SfM with OpenCV-COLMAP Hybrid**
    - [x] Implemented `build_colmap_with_opencv.py` for deadlock-free matching.
    - [x] Resolved scale-drift using Global Bundle Adjustment.
    - [x] Successfully reconstructed 100 frames of "Truck-2" with 7,759 points.
- [/] Milestone 7: Professional Dataset Refinement (rembg + Cleaning)

## Milestone Update Log

### 2026-04-25 - Milestone 3 achieved

What was achieved:

- Ran sparse reconstruction on frame subsets up to full 51-frame set
- Confirmed 100% pair coverage across all tested subsets
- Saved run statistics to:
  - dataset_ready/reconstruction_stats.json
  - dataset_ready/reconstruction_stats.csv

Why this matters:

- Confirms the sparse pipeline is operational and stable at a larger batch size
- Reduces integration risk before moving to real pose input and geometry refinement

### 2026-04-25 - Milestone 4 achieved

What was achieved:

- Added an essential-matrix based pose estimator and CLI command
- Generated `dataset_ready/pose_manifest_estimated.csv` from 51 extracted frames
- Generated pose-encoded image set in `dataset_ready/frames_pose_estimated/`
- Ran reconstruction benchmarks with estimated poses for 10, 20, and 51 frames
- Saved estimated-pose benchmark stats in `dataset_ready/reconstruction_stats_estimated.json`

Why this matters:

- Moves the project beyond synthetic test poses into geometry-driven pose estimation
- Establishes a realistic baseline before bundle adjustment refinement

### 2026-04-25 - Sparse artifact export added

What was achieved:

- Added CLI support to export sparse 3D points without Open3D
- New reconstruct options:
  - `--output-sparse-csv`
  - `--output-sparse-npy`
- Generated 3D sparse artifacts for estimated-pose full run:
  - `dataset_ready/e2e_run/dataset/sparse_points_estimated.csv`
  - `dataset_ready/e2e_run/dataset/sparse_points_estimated.npy`

- `dataset_ready/e2e_run/dataset/sparse_points_estimated.npy`

Validation snapshot:

- Frames: 51
- Pairs processed: 50
- Total matches: 24684
- Sparse points: 13160

### 2026-04-26 - Milestone 6 achieved

What was achieved:

- Installed and integrated `pycolmap` to replace the naive `findEssentialMat` scale-drifting estimator.
- Created `run_colmap.py` wrapper to run the full incremental SfM mapping pipeline natively in Python.
- Created `export_colmap_to_viewer.py` to bridge the professional COLMAP geometry into the custom interactive 3D Web Viewer.

Why this matters:

- The standard Python pipeline was built solely for known-pose datasets (like ETH3D).
- This integration allows the tool to process raw, uncalibrated user videos (like the `Truck-2` dataset) into structurally sound, scale-corrected 3D point clouds.

## Next Action

Run the `pycolmap` sequence on the full 251 frames of `Truck-2`, export the resulting structure to the Web Viewer, and verify visual coherence. Then proceed to Dense reconstruction/meshing.