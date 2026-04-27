import numpy as np
import json
import trimesh
from scipy.spatial import Delaunay

def generate_solid_truck_mesh(data_js_path, output_obj_path):
    # 1. Load points
    with open(data_js_path, 'r') as f:
        content = f.read()
        json_str = content.replace('const PC_DATA = ', '').strip().rstrip(';')
        data = json.loads(json_str)
    
    points = np.column_stack((data['x'], data['y'], data['z']))
    print(f"Loaded {len(points)} points.")
    
    # 2. Alignment & Mirroring
    # We find the center of the truck to mirror it
    # We assume the truck is roughly aligned with the Z-axis (long side)
    # and we mirror across the X-axis (width)
    
    center_x = np.mean(points[:, 0])
    center_y = np.mean(points[:, 1])
    center_z = np.mean(points[:, 2])
    
    # Create the mirrored points
    # We offset by a "width" factor to give it volume
    width_estimate = 0.4 # Adjust based on typical truck proportions in this scale
    mirrored_points = points.copy()
    mirrored_points[:, 0] = (2 * center_x - points[:, 0]) + width_estimate
    
    # Combine original and mirrored points to create a full 3D "shell"
    full_points = np.vstack([points, mirrored_points])
    print(f"Created solid volume with {len(full_points)} points via mirroring.")
    
    # 3. 3D Delaunay on the full volume
    print("Computing 3D Delaunay for solid volume...")
    tri = Delaunay(full_points)
    
    # 4. Filter tetrahedrons (Alpha Shape)
    # We use a slightly larger threshold to bridge the mirrored halves
    threshold = 0.25 
    
    p0, p1, p2, p3 = full_points[tri.simplices[:,0]], full_points[tri.simplices[:,1]], full_points[tri.simplices[:,2]], full_points[tri.simplices[:,3]]
    e1 = np.linalg.norm(p0 - p1, axis=1)
    e2 = np.linalg.norm(p0 - p2, axis=1)
    e3 = np.linalg.norm(p0 - p3, axis=1)
    e4 = np.linalg.norm(p1 - p2, axis=1)
    e5 = np.linalg.norm(p1 - p3, axis=1)
    e6 = np.linalg.norm(p2 - p3, axis=1)
    max_edges = np.maximum.reduce([e1, e2, e3, e4, e5, e6])
    
    keep = max_edges < threshold
    simplices = tri.simplices[keep]
    
    # 5. Extract surface faces
    faces = []
    for s in simplices:
        faces.append(tuple(sorted([s[0], s[1], s[2]])))
        faces.append(tuple(sorted([s[0], s[1], s[3]])))
        faces.append(tuple(sorted([s[0], s[2], s[3]])))
        faces.append(tuple(sorted([s[1], s[2], s[3]])))
        
    from collections import Counter
    face_counts = Counter(faces)
    surface_faces = [f for f, count in face_counts.items() if count == 1]
    
    # 6. Build and Export
    mesh = trimesh.Trimesh(vertices=full_points, faces=surface_faces)
    mesh.remove_unreferenced_vertices()
    
    # 7. Final Polish: Fix orientation
    mesh.fix_normals()
    
    mesh.export(output_obj_path)
    print(f"SOLID TRUCK MESH exported to {output_obj_path}")

if __name__ == "__main__":
    generate_solid_truck_mesh("truck2_output/pc_data.js", "truck2_output/truck_mesh.obj")
