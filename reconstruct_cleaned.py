import subprocess
import os
import sys
import pycolmap
from pathlib import Path

def run_command(cmd):
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"Error executing command: {cmd}")
        sys.exit(1)

def master_pipeline():
    print("=== STARTING MASTER 3D RECONSTRUCTION PIPELINE (v4) ===")
    
    images_dir = "Truck-2_Cleaned"
    output_dir = "truck2_output"
    db_path = "opencv_matches.db"
    
    # 1. Dataset Refinement & Matching
    print("\n[STEP 1/3] Building matches database from cleaned dataset...")
    run_command(f"{sys.executable} refine_dataset.py") 
    run_command(f"{sys.executable} build_colmap_with_opencv.py")
    
    # 2. PyCOLMAP Mapping (Native Python)
    print("\n[STEP 2/3] Performing 3D Incremental Mapping (PyCOLMAP)...")
    os.makedirs(output_dir, exist_ok=True)
    sparse_path = Path(output_dir) / "sparse"
    if sparse_path.exists():
        import shutil
        shutil.rmtree(sparse_path)
    sparse_path.mkdir(exist_ok=True)
    
    # Pipeline Options
    options = pycolmap.IncrementalPipelineOptions()
    options.min_model_size = 5 # Allow smaller reconstructions
    options.num_threads = 4 # Speed up on Mac
    
    # Run mapping natively
    maps = pycolmap.incremental_mapping(db_path, images_dir, sparse_path, options)
    
    if not maps:
        print("ERROR: Incremental mapping failed. No models were built.")
        sys.exit(1)
        
    # Get the best map
    best_map_idx = max(maps.keys(), key=lambda i: maps[i].num_images())
    best_map = maps[best_map_idx]
    
    # Write as TEXT for viewer
    best_map.write_text(str(sparse_path))
    print(f"Successfully built model with {best_map.num_images()} images and {best_map.num_points3D()} points.")
    
    # Export to JS for viewer
    points_txt = sparse_path / "points3D.txt"
    run_command(f"{sys.executable} export_colmap_to_viewer.py {points_txt} {output_dir}/pc_data.js")
    
    # 3. Mesh Generation with Symmetry
    print("\n[STEP 3/3] Generating Solid 3D Mesh...")
    run_command(f"{sys.executable} generate_mesh.py")
    
    print("\n=== PIPELINE COMPLETE! ===")
    print("Open truck2_output/viewer.html to see your solid, clean truck.")

if __name__ == "__main__":
    master_pipeline()
