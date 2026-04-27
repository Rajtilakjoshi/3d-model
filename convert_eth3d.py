#!/usr/bin/env python3
"""
Convert ETH3D dataset format to our photogrammetry pipeline format.
"""

import os
import json
import numpy as np
from pathlib import Path
import shutil

def parse_cameras_txt(cameras_path):
    """Parse COLMAP cameras.txt file."""
    intrinsics = {}
    with open(cameras_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line:
                continue
            parts = line.split()
            camera_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = [float(p) for p in parts[4:]]
            
            if model == 'PINHOLE':
                fx, fy, cx, cy = params
                intrinsics[camera_id] = {
                    'fx': fx,
                    'fy': fy,
                    'cx': cx,
                    'cy': cy,
                    'width': width,
                    'height': height
                }
            else:
                print(f"Warning: Unsupported camera model {model}")
    
    return intrinsics

def parse_images_txt(images_path):
    """Parse COLMAP images.txt file."""
    poses = {}
    with open(images_path, 'r') as f:
        lines = f.readlines()
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith('#') or not line:
                i += 1
                continue
            
            # Parse extrinsic line
            parts = line.split()
            image_id = int(parts[0])
            qw, qx, qy, qz = [float(p) for p in parts[1:5]]
            tx, ty, tz = [float(p) for p in parts[5:8]]
            camera_id = int(parts[8])
            image_name = parts[9]
            
            # Convert quaternion to rotation matrix
            # COLMAP uses Hamilton convention
            R = quaternion_to_rotation_matrix(qw, qx, qy, qz)
            t = np.array([tx, ty, tz])
            
            # Store pose (camera extrinsic: world to camera)
            poses[image_name] = {
                'R': R.tolist(),
                't': t.tolist()
            }
            
            # Skip the keypoints line
            i += 2
    
    return poses

def quaternion_to_rotation_matrix(qw, qx, qy, qz):
    """Convert quaternion to rotation matrix (Hamilton convention)."""
    # Normalize quaternion
    norm = np.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
    qw, qx, qy, qz = qw/norm, qx/norm, qy/norm, qz/norm
    
    R = np.array([
        [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx**2 - 2*qy**2]
    ])
    return R

def convert_eth3d_to_pipeline(eth3d_path, output_path):
    """Convert ETH3D dataset to our pipeline format."""
    eth3d_path = Path(eth3d_path)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Parse calibration files
    cameras_txt = eth3d_path / 'dslr_calibration_undistorted' / 'cameras.txt'
    images_txt = eth3d_path / 'dslr_calibration_undistorted' / 'images.txt'
    
    if not cameras_txt.exists() or not images_txt.exists():
        raise FileNotFoundError("cameras.txt or images.txt not found")
    
    intrinsics = parse_cameras_txt(cameras_txt)
    poses = parse_images_txt(images_txt)
    
    # Assume single camera (most common case)
    if len(intrinsics) != 1:
        print(f"Warning: {len(intrinsics)} cameras found, using first one")
    
    camera_id = list(intrinsics.keys())[0]
    intrin = intrinsics[camera_id]
    
    # Save intrinsics.json
    intrinsics_json = {
        'matrix': [
            [intrin['fx'], 0, intrin['cx']],
            [0, intrin['fy'], intrin['cy']],
            [0, 0, 1]
        ],
        'distortion': [],  # Assuming no distortion for undistorted images
        'image_size': [intrin['width'], intrin['height']]
    }
    
    with open(output_path / 'intrinsics.json', 'w') as f:
        json.dump(intrinsics_json, f, indent=2)
    
    # Copy and rename images
    images_dir = eth3d_path / 'images' / 'dslr_images_undistorted'
    if not images_dir.exists():
        raise FileNotFoundError("dslr_images_undistorted directory not found")
    
    # Create frames directory
    frames_dir = output_path / 'frames'
    frames_dir.mkdir(exist_ok=True)
    
    # Sort image files by name (DSC_0634.JPG etc.)
    image_files = sorted(images_dir.glob('*.JPG'))
    
    frame_poses = {}
    for idx, img_path in enumerate(image_files):
        frame_name = f'frame_{idx:04d}.jpg'
        shutil.copy2(img_path, frames_dir / frame_name)
        
        # Find corresponding pose (image name should match the path in images.txt)
        original_name = f"dslr_images_undistorted/{img_path.name}"
        if original_name in poses:
            frame_poses[frame_name] = poses[original_name]
        else:
            print(f"Warning: No pose found for {original_name}")
    
    # Save poses.json
    with open(output_path / 'poses.json', 'w') as f:
        json.dump(frame_poses, f, indent=2)
    
    print(f"Converted {len(frame_poses)} frames")
    print(f"Output saved to {output_path}")
    return len(frame_poses)

if __name__ == '__main__':
    import sys
    if len(sys.argv) != 3:
        print("Usage: python convert_eth3d.py <eth3d_path> <output_path>")
        sys.exit(1)
    
    eth3d_path = sys.argv[1]
    output_path = sys.argv[2]
    convert_eth3d_to_pipeline(eth3d_path, output_path)