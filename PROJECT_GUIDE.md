# Photogrammetry Reconstruction Project Guide

## 1. What This Project Is

This project is a photogrammetric reconstruction pipeline. The goal is to recover 3D geometry from a sequence of 2D images by using known camera poses, calibrated intrinsics, feature matching, triangulation, and surface reconstruction.

The project supports two main workflows:
1. **Known Poses**: Camera pose is expected to come from the image filename, and calibration is provided separately (faster and more controlled).
2. **Unknown Poses (Raw Video)**: A robust Structure-from-Motion (SfM) engine powered by PyCOLMAP automatically computes camera poses, focal lengths, and sparse geometry for raw uncalibrated datasets (like `Truck-2`).

The long-term target is:

- take a folder of photos
- EITHER read camera pose information from filenames OR run PyCOLMAP to calculate exact poses and scales
- load camera intrinsics from calibration (if known) or self-calibrate
- detect and match features between images
- triangulate matched points into a sparse 3D cloud
- optionally refine the result
- create a dense point cloud and a watertight mesh

## 2. What We Have Built So Far

The current repo is a working scaffold, not the final full reconstruction system.

### Implemented pieces

- Pose parsing from filenames in `src/photogrammetry/poses.py`
- Camera intrinsics model and calibration helpers in `src/photogrammetry/calibration.py`
- Feature extraction and descriptor matching in `src/photogrammetry/features.py`
- Triangulation helpers in `src/photogrammetry/triangulation.py`
- A reconstruction pipeline wrapper in `src/photogrammetry/reconstruction.py`
- Point cloud and Poisson meshing helpers in `src/photogrammetry/meshing.py`
- A CLI entry point in `src/photogrammetry/cli.py`
- Native PyCOLMAP wrapper script (`run_colmap.py`) for processing raw videos without known poses
- Viewer export script (`export_colmap_to_viewer.py`) to visualize the point cloud interactively

### Project setup changes

- Added `pyproject.toml` for packaging and dependencies
- Added a README overview
- Made `open3d` optional as a `meshing` extra because it does not have a compatible wheel for this Python 3.14 environment
- Installed `pycolmap` to natively support unknown-pose global structure-from-motion mappings
- Installed and verified `numpy`, `pytest`, and `opencv-contrib-python` in the workspace virtualenv

## 3. What Has Been Verified

These checks have already passed:

- the Python package imports for the core scaffold
- the pose parser behavior on a sample filename
- the test suite with the workspace virtualenv
- OpenCV import in the workspace virtualenv

### Calibration result from the attached chessboard set

The attached `chessImages/` folder was used successfully for camera calibration.

Result:

- inner-corner grid detected on all 14 images
- board size used: `7 x 10` inner corners
- calibration image size: `1280 x 720`
- saved intrinsics file: `chessImages/camera_intrinsics.json`

### Verified command

Use the workspace virtualenv, not the raw system interpreter:

```bash
/Users/suyashawari/Developer/raj/.venv/bin/python -m pytest
```

That command currently passes.

### Verified environment status

- `numpy` is installed
- `pytest` is installed
- `opencv-contrib-python` is installed
- `cv2` imports successfully
- `open3d` is not installed because there is no compatible wheel for this Python 3.14 environment

That means the environment is ready for calibration and sparse reconstruction, but meshing with Open3D is still optional and blocked by platform support.

## 4. What To Do First

Do one thing at a time.

### Step 1: Prepare calibration images

Take 10 to 20 clear photos of the same physical chessboard pattern.

Requirements:

- same chessboard in all photos
- good lighting
- sharp images
- different angles and distances
- no motion blur
- store them together in one folder inside the repo

A good folder name is:

```text
data/calibration/
```

Keep the filenames unchanged.

### Step 2: Calibrate the camera

Use OpenCV chessboard calibration to compute:

- the 3x3 camera intrinsics matrix
- distortion coefficients
- optional image size metadata

This produces the intrinsics file that the rest of the pipeline needs.

### Step 3: Validate the calibration output

Before moving on, check that:

- the chessboard corners are detected in multiple images
- the intrinsics matrix is numeric and 3x3
- the distortion values are saved
- the saved file can be loaded again by the project

### Step 4: Use a small reconstruction test set

After calibration works, move to 2 or 3 normal scene images.

Make sure their filenames contain the pose information in the expected format.

Example idea:

```text
IMG_X_Y_Z_yaw_pitch.jpg
```

The project currently assumes the filename contains:

- translation `x, y, z`
- yaw
- pitch
- optional roll

## 5. How The Pipeline Works

### A. Pose mapping

The filename is parsed into a camera pose.

This gives:

- rotation matrix `R`
- translation vector `t`

That pose is used as the known extrinsic camera transform.

### B. Intrinsics loading

The calibration step gives the intrinsics matrix `K`.

The projection matrix becomes:

```text
P = K [R | t]
```

### C. Feature extraction

OpenCV detects keypoints and descriptors in each image.

The scaffold supports:

- SIFT
- ORB

### D. Matching

Descriptors are matched between image pairs.

The code uses:

- FLANN matching where appropriate
- Lowe ratio filtering to reject weak matches

### E. Triangulation

Matched 2D points from two views are triangulated into 3D points.

That gives a sparse point cloud.

### F. Surface reconstruction

Once the sparse point cloud is reliable, the next stage is to:

- estimate normals
- densify or merge points
- run Poisson surface reconstruction
- export a watertight mesh

## 6. How To Verify Each Stage

### Verify calibration

Check that:

- chessboard corners are found
- the saved intrinsics JSON loads correctly
- the matrix shape is 3x3
- distortion data is present

### Verify pose parsing

Check that a sample filename like:

```text
IMG_1_2_3_90_15.jpg
```

parses into:

- translation `[1, 2, 3]`
- a valid 3x3 rotation matrix

### Verify matching

For two test images:

- extract features
- ensure descriptors are not `None`
- ensure enough matches survive ratio filtering

### Verify triangulation

After matching:

- triangulated points should have shape `(N, 3)`
- points should not all collapse to zero
- points should be in front of both cameras where possible

### Verify sparse reconstruction

The output should be a point cloud that can be:

- saved
- visualized
- inspected for obvious outliers

### Verify meshing later

When Open3D is available:

- estimate normals
## 7. What Comes Next After Verification

- **Hybrid OpenCV-COLMAP SfM**: A robust pipeline (`build_colmap_with_opencv.py`) that uses OpenCV for feature matching (to avoid Apple Silicon deadlocks) and PyCOLMAP for global structure optimization.
- **Scale-Drift Resolution**: Uses Global Bundle Adjustment to ensure consistent physical scale across 100+ frame sequences.
1. Add a real input folder for scene images
2. Reconstruct from a pair of images end to end
3. Add pairwise or multi-view matching across more images
4. Filter bad correspondences with geometric checks
5. Add reprojection error checks
6. Add bundle adjustment for refinement
7. Add dense reconstruction if needed
8. Add meshing export

## 8. Recommended Order Of Work

Do not try to implement everything at once.

Use this order:

1. camera calibration
2. filename pose parsing
3. feature extraction
4. matching
5. triangulation
6. sparse point cloud export
7. bundle adjustment
8. dense reconstruction
9. meshing

This order matters because each stage depends on the previous one being correct.

## 9. Current Environment Notes

The current environment is a Python 3.14 workspace virtualenv.

To use the CLI directly from the repository root, install the project in editable mode first:

```bash
/Users/suyashawari/Developer/raj/.venv/bin/pip install -e .
```

### Working command

```bash
/Users/suyashawari/Developer/raj/.venv/bin/python -m pytest
```

### Important note

`open3d` is not currently installable in this environment from wheels, so meshing should be treated as a later optional step or moved to a Python version that supports `open3d` properly.

## 10. Final Goal

The final goal of this project is to produce a reliable reconstruction pipeline that can:

- accept a folder of calibrated images
- use known camera poses from filenames
- reconstruct a sparse 3D scene
- refine geometry where needed
- generate a dense point cloud
- output a smooth watertight mesh
- eventually run efficiently on constrained hardware

The project is not finished yet, but the foundation is now in place.

## 11. Suggested Next Action

The next concrete action is:

- use `dataset_ready/` as the handoff dataset folder
- keep the extracted frames in `dataset_ready/frames/`
- keep the calibration file in `dataset_ready/intrinsics.json`
- fill `dataset_ready/pose_manifest.csv` before reconstruction
- run the first image-pair reconstruction test from that folder
