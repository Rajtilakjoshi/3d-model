#!/usr/bin/env python3
"""
Best-effort end-to-end truck reconstruction for Truck-2_Cleaned.

Pipeline:
1) Sparse SfM via PyCOLMAP (features, matching, mapping)
2) Attempt dense reconstruction (undistort -> patch match -> stereo fusion)
3) Attempt Poisson meshing
4) Fallback to alpha-shape style mesh from sparse cloud
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pycolmap
import trimesh
from scipy.spatial import Delaunay


def _num_images(rec: pycolmap.Reconstruction) -> int:
    if hasattr(rec, "num_images"):
        return int(rec.num_images())
    if hasattr(rec, "num_reg_images"):
        return int(rec.num_reg_images())
    return 0


def _collect_sparse_points(rec: pycolmap.Reconstruction) -> np.ndarray:
    pts = []
    for _, pt in rec.points3D.items():
        if pt.track.length() >= 3:
            pts.append(pt.xyz)
    if not pts:
        return np.empty((0, 3), dtype=np.float64)
    return np.array(pts, dtype=np.float64)


def _save_summary(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2))


def _alpha_shape_mesh(points: np.ndarray, output_obj: Path) -> tuple[bool, str]:
    if len(points) < 30:
        return False, f"Not enough points for meshing: {len(points)}"

    center = points.mean(axis=0)
    points = points - center

    tri = Delaunay(points)
    simplices = tri.simplices

    p0 = points[simplices[:, 0]]
    p1 = points[simplices[:, 1]]
    p2 = points[simplices[:, 2]]
    p3 = points[simplices[:, 3]]

    e1 = np.linalg.norm(p0 - p1, axis=1)
    e2 = np.linalg.norm(p0 - p2, axis=1)
    e3 = np.linalg.norm(p0 - p3, axis=1)
    e4 = np.linalg.norm(p1 - p2, axis=1)
    e5 = np.linalg.norm(p1 - p3, axis=1)
    e6 = np.linalg.norm(p2 - p3, axis=1)
    max_edges = np.maximum.reduce([e1, e2, e3, e4, e5, e6])

    edge_threshold = float(np.quantile(max_edges, 0.35))
    keep = max_edges < edge_threshold
    kept = simplices[keep]
    if len(kept) == 0:
        return False, "Alpha-shape filter removed all tetrahedra"

    faces = []
    for s in kept:
        faces.append(tuple(sorted((s[0], s[1], s[2]))))
        faces.append(tuple(sorted((s[0], s[1], s[3]))))
        faces.append(tuple(sorted((s[0], s[2], s[3]))))
        faces.append(tuple(sorted((s[1], s[2], s[3]))))
    counts = Counter(faces)
    surface_faces = [f for f, c in counts.items() if c == 1]
    if len(surface_faces) < 10:
        return False, "Too few surface faces after alpha-shape extraction"

    mesh = trimesh.Trimesh(vertices=points, faces=np.array(surface_faces), process=True)
    # trimesh>=4 uses face masks via update_faces instead of remove_* helpers.
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    mesh.export(output_obj)
    return True, f"Alpha-shape mesh exported with {len(mesh.vertices)} vertices and {len(mesh.faces)} faces"


def run_pipeline(images_dir: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir = output_dir / "sparse"
    dense_dir = output_dir / "dense"
    db_path = output_dir / "database.db"
    sparse_ply = output_dir / "sparse.ply"
    fused_ply = output_dir / "fused.ply"
    poisson_ply = output_dir / "mesh_poisson.ply"
    alpha_obj = output_dir / "mesh_alpha.obj"

    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    if dense_dir.exists():
        shutil.rmtree(dense_dir)
    if db_path.exists():
        db_path.unlink()
    sparse_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {
        "images_dir": str(images_dir),
        "output_dir": str(output_dir),
        "dense_attempted": False,
        "dense_succeeded": False,
        "poisson_attempted": False,
        "poisson_succeeded": False,
        "alpha_fallback_succeeded": False,
    }

    pycolmap.extract_features(db_path, images_dir)

    mopts = pycolmap.FeatureMatchingOptions()
    mopts.num_threads = 2
    pycolmap.match_sequential(db_path, matching_options=mopts)

    iopts = pycolmap.IncrementalPipelineOptions()
    iopts.min_model_size = 5
    iopts.num_threads = 4
    maps = pycolmap.incremental_mapping(db_path, images_dir, sparse_dir, options=iopts)
    if not maps:
        raise RuntimeError("Incremental mapping failed: no models were reconstructed.")

    best_idx = max(maps.keys(), key=lambda idx: _num_images(maps[idx]))
    rec = maps[best_idx]
    rec.write(sparse_dir)
    rec.export_PLY(sparse_ply)

    summary["registered_images"] = _num_images(rec)
    summary["sparse_points3D"] = int(rec.num_points3D())
    summary["sparse_ply"] = str(sparse_ply)

    try:
        summary["dense_attempted"] = True
        pycolmap.undistort_images(
            output_path=dense_dir,
            input_path=sparse_dir,
            image_path=images_dir,
        )
        pycolmap.patch_match_stereo(workspace_path=dense_dir)
        pycolmap.stereo_fusion(output_path=fused_ply, workspace_path=dense_dir)
        summary["dense_succeeded"] = True
        summary["fused_ply"] = str(fused_ply)
    except Exception as exc:
        summary["dense_error"] = str(exc)

    # Important safety: COLMAP Poisson expects normals and may abort the process
    # when called with sparse clouds lacking normals. Only run it on fused dense output.
    if fused_ply.exists():
        try:
            summary["poisson_attempted"] = True
            pycolmap.poisson_meshing(fused_ply, poisson_ply)
            summary["poisson_succeeded"] = True
            summary["poisson_mesh"] = str(poisson_ply)
        except Exception as exc:
            summary["poisson_error"] = str(exc)
    else:
        summary["poisson_error"] = "Skipped: no fused dense point cloud (CUDA dense stereo unavailable)"

    if not poisson_ply.exists():
        pts = _collect_sparse_points(rec)
        ok, msg = _alpha_shape_mesh(pts, alpha_obj)
        summary["alpha_fallback_succeeded"] = bool(ok)
        summary["alpha_message"] = msg
        if ok:
            summary["alpha_mesh"] = str(alpha_obj)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Best-effort truck 3D reconstruction")
    parser.add_argument("--images", default="Truck-2_Cleaned", help="Input image folder")
    parser.add_argument("--output", default="truck2_ultimate_output", help="Output folder")
    args = parser.parse_args()

    images_dir = Path(args.images).resolve()
    output_dir = Path(args.output).resolve()
    if not images_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {images_dir}")

    summary = run_pipeline(images_dir=images_dir, output_dir=output_dir)
    summary_path = output_dir / "summary.json"
    _save_summary(summary_path, summary)

    print("=== ULTIMATE RECONSTRUCTION DONE ===")
    print(f"Summary: {summary_path}")
    for key in ("sparse_ply", "fused_ply", "poisson_mesh", "alpha_mesh"):
        if key in summary:
            print(f"{key}: {summary[key]}")
    if "dense_error" in summary:
        print(f"dense_error: {summary['dense_error']}")
    if "poisson_error" in summary:
        print(f"poisson_error: {summary['poisson_error']}")
    if "alpha_message" in summary:
        print(f"alpha_message: {summary['alpha_message']}")


if __name__ == "__main__":
    main()
