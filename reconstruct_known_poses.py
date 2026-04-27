#!/usr/bin/env python3
"""
Run reconstruction on ETH3D dataset with known poses.
"""

import json
import numpy as np
from pathlib import Path
from photogrammetry.calibration import load_intrinsics_from_json
from photogrammetry.models import ReconstructionConfig, SparseReconstruction, CameraPose
from photogrammetry.reconstruction import ReconstructionPipeline
from photogrammetry.bundle_adjustment import bundle_adjustment
from photogrammetry.cli import write_ply

def load_poses_from_json(poses_path):
    """Load poses from JSON file."""
    with open(poses_path, 'r') as f:
        data = json.load(f)
    
    poses = {}
    for frame_name, pose_data in data.items():
        R = np.array(pose_data['R'])
        t = np.array(pose_data['t'])
        poses[frame_name] = (R, t)
    return poses

def run_reconstruction_with_known_poses(dataset_path, intrinsics_path, poses_path, output_ply, bundle_adjust=False):
    """Run reconstruction using known poses."""
    dataset_path = Path(dataset_path)
    intrinsics = load_intrinsics_from_json(intrinsics_path)
    poses = load_poses_from_json(poses_path)
    
    config = ReconstructionConfig()
    pipeline = ReconstructionPipeline(intrinsics, config)
    
    # Get all frame paths
    frames_dir = dataset_path / 'frames'
    frame_paths = sorted(frames_dir.glob('*.jpg'))
    
    # Filter frames that have poses
    valid_frames = []
    valid_poses = []
    for path in frame_paths:
        frame_name = path.name
        if frame_name in poses:
            valid_frames.append(path)
            R, t = poses[frame_name]
            pose_obj = CameraPose(rotation=R, translation=t)
            valid_poses.append(pose_obj)
    
    print(f"Found {len(valid_frames)} frames with poses")
    
    if len(valid_frames) < 2:
        print("Need at least 2 frames")
        return
    
    # Run reconstruction
    result = pipeline.reconstruct_with_known_poses(valid_frames, valid_poses)
    
    print(f"Pairs processed: {result.pair_count}")
    print(f"Total matches: {result.match_count}")
    print(f"Sparse points: {len(result.sparse.points)}")
    
    if bundle_adjust and len(result.sparse.points) > 0:
        print("Running bundle adjustment...")
        result.sparse = bundle_adjustment(intrinsics, result.sparse)
        print(f"Refined sparse points: {len(result.sparse.points)}")
    
    if output_ply:
        write_ply(result.sparse.points, output_ply, result.sparse.colors)
        print(f"Wrote PLY to {output_ply}")

if __name__ == '__main__':
    import sys
    if len(sys.argv) != 5:
        print("Usage: python reconstruct_known_poses.py <dataset_path> <intrinsics.json> <poses.json> <output.ply>")
        sys.exit(1)
    
    dataset_path = sys.argv[1]
    intrinsics_path = sys.argv[2]
    poses_path = sys.argv[3]
    output_ply = sys.argv[4]
    
    run_reconstruction_with_known_poses(dataset_path, intrinsics_path, poses_path, output_ply, bundle_adjust=True)