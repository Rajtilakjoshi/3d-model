#!/usr/bin/env python3
"""
Run robust 3D reconstruction using pycolmap (COLMAP SfM pipeline).
This handles uncalibrated/unknown-pose sequences like Truck-2 natively.
"""

import pycolmap
import argparse
from pathlib import Path
import shutil

def run_colmap_pipeline(images_dir, output_dir, use_sequential_matcher=False):
    images_dir = Path(images_dir).resolve()
    output_dir = Path(output_dir).resolve()
    
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
        
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / "database.db"
    
    # if db_path.exists():
    #     print("Removing old database...")
    #     db_path.unlink()

    print(f"=== Starting PyCOLMAP Pipeline ===")
    print(f"Images directory: {images_dir}")
    print(f"Output directory: {output_dir}")
    
    # 1. Feature Extraction
    print("\n--- 1. Extracting SIFT Features ---")
    # pycolmap.extract_features(db_path, images_dir)

    # 2. Feature Matching
    print("\n--- 2. Matching Features ---")
    print("Using exhaustive matching (with limited threads to avoid hangs)...")
    match_options = pycolmap.FeatureMatchingOptions()
    match_options.num_threads = 2
    pycolmap.match_exhaustive(db_path, match_options)
    
    # 3. Incremental SfM Mapping
    print("\n--- 3. Incremental Mapping & Global Bundle Adjustment ---")
    sparse_dir = output_dir / "sparse"
    sparse_dir.mkdir(exist_ok=True)
    
    # Run mapping
    maps = pycolmap.incremental_mapping(db_path, images_dir, sparse_dir)
    
    if not maps:
        print("\nERROR: Incremental mapping failed. Could not build any models.")
        return False
        
    print(f"\nSuccessfully built {len(maps)} independent models/components.")
    
    # Select the largest model (map with most registered images)
    largest_map_idx = max(maps.keys(), key=lambda i: maps[i].num_images())
    best_map = maps[largest_map_idx]
    
    print(f"\n--- Best Model Stats (Component {largest_map_idx}) ---")
    print(f"Registered images: {best_map.num_images()}")
    print(f"3D points: {best_map.num_points3D()}")
    
    # Export to PLY
    ply_path = output_dir / "colmap_sparse.ply"
    best_map.write(sparse_dir) # Write binary formats to sparse/
    best_map.export_PLY(ply_path)
    print(f"\nExported dense point cloud to: {ply_path}")
    
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run COLMAP SfM pipeline")
    parser.add_argument("images_dir", help="Directory containing images")
    parser.add_argument("output_dir", help="Output directory")
    parser.add_argument("--sequential", action="store_true", help="Use sequential matcher instead of exhaustive (faster for videos)")
    
    args = parser.parse_args()
    run_colmap_pipeline(args.images_dir, args.output_dir, args.sequential)
