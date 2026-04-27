#!/usr/bin/env python3
"""
Convert COLMAP PLY to pc_data.js for the 3D Viewer.
"""

import sys
import json
import numpy as np
from pathlib import Path

def convert_ply_to_js(ply_path, js_path, max_points=100000):
    ply_path = Path(ply_path)
    if not ply_path.exists():
        raise FileNotFoundError(f"PLY file not found: {ply_path}")
        
    pts, clrs = [], []
    header_done = False
    with open(ply_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not header_done:
                if line == 'end_header': header_done = True
                continue
            
            vals = line.split()
            if len(vals) >= 6:
                pts.append([float(vals[0]), float(vals[1]), float(vals[2])])
                clrs.append([int(vals[3]), int(vals[4]), int(vals[5])])
                
    if not pts:
        print("No points found in PLY.")
        return
        
    pts_arr = np.array(pts, dtype=float)
    clr_arr = np.array(clrs, dtype=int)
    print(f"Loaded {len(pts_arr)} points from {ply_path.name}")
    
    # Subsample if too large
    if len(pts_arr) > max_points:
        import random
        random.seed(42)
        idx = sorted(random.sample(range(len(pts_arr)), max_points))
        pts_arr = pts_arr[idx]
        clr_arr = clr_arr[idx]
        print(f"Subsampled down to {max_points} points.")
        
    # Statistical outlier removal (3 sigma)
    mean, std = pts_arr.mean(0), pts_arr.std(0)
    mask = np.all(np.abs(pts_arr - mean) < 3.0*std, axis=1)
    pts_c = pts_arr[mask]
    clr_c = clr_arr[mask]
    
    # Normalize to unit cube [0, 1]
    lo, hi = pts_c.min(0), pts_c.max(0)
    scale = (hi - lo).max()
    center = (lo + hi) / 2
    pts_n = (pts_c - center) / scale + 0.5
    
    xs = [round(float(x), 4) for x in pts_n[:,0]]
    ys = [round(float(y), 4) for y in pts_n[:,1]]
    zs = [round(float(z), 4) for z in pts_n[:,2]]
    rs = [int(r) for r in clr_c[:,0]]
    gs = [int(g) for g in clr_c[:,1]]
    bs = [int(b) for b in clr_c[:,2]]

    data = {
        'n': len(pts_n),
        'x': xs, 'y': ys, 'z': zs,
        'r': rs, 'g': gs, 'b': bs
    }

    json_str = json.dumps(data, separators=(',',':'))
    with open(js_path, 'w') as f:
        f.write(f"const PC_DATA = {json_str};")
        
    print(f"Successfully wrote {len(pts_n)} points to {js_path}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python export_colmap_to_viewer.py <input.ply> <output.js>")
        sys.exit(1)
    convert_ply_to_js(sys.argv[1], sys.argv[2])
