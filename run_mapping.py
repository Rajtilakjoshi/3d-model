import pycolmap
from pathlib import Path
import json
import numpy as np
import os

def export_to_viewer(reconstruction, output_js):
    points = []
    colors = []
    
    # Get 3D points
    for pt_id, pt in reconstruction.points3D.items():
        if pt.track.length() >= 2: # Only keep points seen in at least 2 images
            points.append(pt.xyz)
            colors.append(pt.color)
            
    if not points:
        print("No 3D points found in reconstruction!")
        return

    pts = np.array(points)
    clrs = np.array(colors)

    # Normalize for viewer
    lo, hi = pts.min(0), pts.max(0)
    scale = (hi - lo).max()
    center = (lo + hi) / 2
    pts_n = (pts - center) / scale + 0.5

    data = {
        'n': len(pts_n),
        'x': [round(float(x), 4) for x in pts_n[:,0]],
        'y': [round(float(y), 4) for y in pts_n[:,1]],
        'z': [round(float(z), 4) for z in pts_n[:,2]],
        'r': clrs[:,0].tolist(),
        'g': clrs[:,1].tolist(),
        'b': clrs[:,2].tolist()
    }
    
    with open(output_js, 'w') as f:
        f.write(f"const PC_DATA = {json.dumps(data, separators=(',',':'))};")
    print(f"Exported {len(pts_n)} 3D points to {output_js}")

def run_mapping(db_path, images_dir, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Running PyCOLMAP incremental mapping...")
    # Incremental mapping takes (database_path, image_path, output_path)
    # We can also pass options if needed
    maps = pycolmap.incremental_mapping(db_path, images_dir, output_dir)
    
    if not maps:
        print("Mapping failed!")
        return
    
    # Take the largest reconstruction
    reconstruction = maps[max(maps.keys())]
    print(f"Reconstruction complete with {reconstruction.num_reg_images()} images and {reconstruction.num_points3D()} points.")
    
    export_to_viewer(reconstruction, "truck2_output/pc_data.js")

if __name__ == "__main__":
    run_mapping("opencv_matches.db", "Truck-2", "colmap_output_custom")
