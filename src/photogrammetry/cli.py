from __future__ import annotations

import argparse
import numpy as np

from .calibration import load_intrinsics_from_json
from .dataset import fill_pose_manifest, prepare_dataset_folder
from .meshing import point_cloud_from_arrays, poisson_mesh_from_point_cloud, write_mesh, write_point_cloud
from .models import CameraIntrinsics, ReconstructionConfig
from .pose_estimation import estimate_poses_for_frames
from .bundle_adjustment import bundle_adjustment
from .reconstruction import ReconstructionPipeline
from .video import extract_frames_from_video
def write_ply(points: np.ndarray, filename: str, colors: np.ndarray | None = None) -> None:
    """Write 3D points to PLY file."""
    with open(filename, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        if colors is not None:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        f.write("end_header\n")
        for i, point in enumerate(points):
            f.write(f"{point[0]} {point[1]} {point[2]}")
            if colors is not None:
                r, g, b = colors[i]
                f.write(f" {int(r)} {int(g)} {int(b)}")
            f.write("\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a photogrammetric reconstruction pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser("extract-video", help="Extract image frames from a video file.")
    extract_parser.add_argument("video", help="Path to the input video file.")
    extract_parser.add_argument("output_directory", help="Folder where extracted frames will be saved.")
    extract_parser.add_argument("--prefix", default="frame", help="Filename prefix for saved frames.")
    extract_parser.add_argument("--start-index", type=int, default=0, help="Starting number for saved frame names.")
    extract_parser.add_argument("--every-n-frames", type=int, default=1, help="Save every Nth frame.")
    extract_parser.add_argument("--format", default="jpg", help="Image format for saved frames.")
    extract_parser.add_argument("--max-frames", type=int, default=None, help="Stop after writing this many frames.")
    extract_parser.set_defaults(handler=_handle_extract_video)

    dataset_parser = subparsers.add_parser(
        "prepare-dataset",
        help="Stage a ready-to-use dataset folder from extracted frames and intrinsics.",
    )
    dataset_parser.add_argument("frames_source", help="Folder containing extracted image frames.")
    dataset_parser.add_argument("dataset_root", help="Destination folder for the prepared dataset.")
    dataset_parser.add_argument("--intrinsics-source", required=True, help="Existing intrinsics JSON file.")
    dataset_parser.add_argument(
        "--clear-existing",
        action="store_true",
        help="Delete the destination folder before staging the dataset.",
    )
    dataset_parser.set_defaults(handler=_handle_prepare_dataset)

    fill_parser = subparsers.add_parser(
        "fill-poses",
        help="Auto-fill the pose manifest with synthetic coordinates for quick pipeline testing.",
    )
    fill_parser.add_argument("manifest", help="Path to pose_manifest.csv")
    fill_parser.add_argument("--model", default="linear", choices=["linear", "circle"])
    fill_parser.add_argument("--step", type=float, default=0.05, help="Step size for linear model (x-axis).")
    fill_parser.add_argument("--radius", type=float, default=1.0, help="Radius for circular model.")
    fill_parser.add_argument("--z", type=float, default=0.0, help="Constant z value for all rows.")
    fill_parser.add_argument("--pitch", type=float, default=0.0, help="Constant pitch value.")
    fill_parser.add_argument("--roll", type=float, default=0.0, help="Constant roll value.")
    fill_parser.set_defaults(handler=_handle_fill_poses)

    estimate_parser = subparsers.add_parser(
        "estimate-poses",
        help="Estimate frame-to-frame poses from image geometry and write a pose manifest.",
    )
    estimate_parser.add_argument("frames_directory", help="Directory containing input frames (.jpg)")
    estimate_parser.add_argument("--intrinsics-json", required=True, help="Path to camera intrinsics JSON")
    estimate_parser.add_argument("--output-manifest", required=True, help="Output CSV path for estimated poses")
    estimate_parser.add_argument("--feature-method", default="sift", choices=["sift", "orb"])
    estimate_parser.add_argument("--matcher", default="flann", choices=["flann", "bf"])
    estimate_parser.add_argument("--match-ratio", type=float, default=0.9)
    estimate_parser.add_argument("--min-match-count", type=int, default=30)
    estimate_parser.set_defaults(handler=_handle_estimate_poses)

    reconstruct_parser = subparsers.add_parser(
        "reconstruct",
        help="Run photogrammetric reconstruction on images whose filenames encode pose information.",
    )
    reconstruct_parser.add_argument("images", nargs="+", help="Image paths whose filenames encode camera poses.")
    reconstruct_parser.add_argument("--intrinsics-json", required=True, help="Path to a saved intrinsics JSON file.")
    reconstruct_parser.add_argument("--output-point-cloud", help="Where to write the sparse point cloud (.ply).")
    reconstruct_parser.add_argument("--output-mesh", help="Where to write the Poisson mesh (.ply or .obj).")
    reconstruct_parser.add_argument("--output-sparse-csv", help="Write sparse 3D points as CSV (x,y,z).")
    reconstruct_parser.add_argument("--output-sparse-npy", help="Write sparse 3D points as NPY binary file.")
    reconstruct_parser.add_argument("--output-ply", help="Write sparse 3D points as PLY file for visualization.")
    reconstruct_parser.add_argument("--feature-method", default="sift", choices=["sift", "orb"])
    reconstruct_parser.add_argument("--matcher", default="flann", choices=["flann", "bf"])
    reconstruct_parser.add_argument("--match-ratio", type=float, default=0.75)
    reconstruct_parser.add_argument("--min-match-count", type=int, default=8, help="Minimum matches needed per pair.")
    reconstruct_parser.add_argument("--bundle-adjust", action="store_true", help="Run bundle adjustment to refine 3D points.")
    reconstruct_parser.set_defaults(handler=_handle_reconstruct)
    return parser


def _load_intrinsics(args: argparse.Namespace) -> CameraIntrinsics:
    if not args.intrinsics_json:
        raise SystemExit("an intrinsics JSON file is required for the first pipeline pass")
    return load_intrinsics_from_json(args.intrinsics_json)


def _handle_extract_video(args: argparse.Namespace) -> int:
    result = extract_frames_from_video(
        video_path=args.video,
        output_directory=args.output_directory,
        prefix=args.prefix,
        start_index=args.start_index,
        every_n_frames=args.every_n_frames,
        image_format=args.format,
        max_frames=args.max_frames,
    )
    print(f"Extracted {result.frames_written} frames into {result.output_directory}")
    return 0


def _handle_prepare_dataset(args: argparse.Namespace) -> int:
    result = prepare_dataset_folder(
        frames_source=args.frames_source,
        dataset_root=args.dataset_root,
        intrinsics_source=args.intrinsics_source,
        clear_existing=args.clear_existing,
    )
    print(f"Prepared dataset at {result.dataset_root}")
    print(f"Frames copied: {result.frames_copied}")
    print(f"Intrinsics file: {result.intrinsics_path}")
    print(f"Pose manifest: {result.pose_manifest_path}")
    return 0


def _handle_fill_poses(args: argparse.Namespace) -> int:
    result = fill_pose_manifest(
        manifest_path=args.manifest,
        model=args.model,
        step=args.step,
        radius=args.radius,
        z_value=args.z,
        pitch_value=args.pitch,
        roll_value=args.roll,
    )
    print(f"Updated rows: {result.rows_updated}")
    print(f"Manifest: {result.manifest_path}")
    return 0


def _handle_estimate_poses(args: argparse.Namespace) -> int:
    intrinsics = load_intrinsics_from_json(args.intrinsics_json)
    result = estimate_poses_for_frames(
        frames_directory=args.frames_directory,
        intrinsics=intrinsics,
        manifest_path=args.output_manifest,
        feature_method=args.feature_method,
        matcher=args.matcher,
        match_ratio=args.match_ratio,
        min_match_count=args.min_match_count,
    )
    print(f"Frames processed: {result.frames_processed}")
    print(f"Successful pairs: {result.successful_pairs}")
    print(f"Manifest: {result.manifest_path}")
    return 0


def _handle_reconstruct(args: argparse.Namespace) -> int:
    intrinsics = _load_intrinsics(args)
    config = ReconstructionConfig(
        feature_method=args.feature_method,
        matcher=args.matcher,
        match_ratio=args.match_ratio,
        min_match_count=args.min_match_count,
    )
    pipeline = ReconstructionPipeline(
        intrinsics=intrinsics,
        config=config,
    )

    result = pipeline.reconstruct(args.images)
    print(f"Pairs processed: {result.pair_count}")
    print(f"Total matches: {result.match_count}")
    print(f"Sparse points: {len(result.sparse.points)}")

    if args.bundle_adjust and len(result.sparse.points) > 0:
        print("Running bundle adjustment...")
        result.sparse = bundle_adjustment(intrinsics, result.sparse)
        print(f"Refined sparse points: {len(result.sparse.points)}")

    if args.output_sparse_csv:
        np.savetxt(args.output_sparse_csv, result.sparse.points, delimiter=",", header="x,y,z", comments="")
        print(f"Wrote sparse points CSV to {args.output_sparse_csv}")

    if args.output_sparse_npy:
        np.save(args.output_sparse_npy, result.sparse.points)
        print(f"Wrote sparse points NPY to {args.output_sparse_npy}")

    if args.output_ply:
        write_ply(result.sparse.points, args.output_ply, result.sparse.colors)
        print(f"Wrote sparse points PLY to {args.output_ply}")

    should_export = bool(args.output_point_cloud or args.output_mesh)
    if should_export and len(result.sparse.points) == 0:
        print("No sparse points produced; skipping point cloud and mesh export.")
        return 0

    point_cloud = None
    if should_export:
        point_cloud = point_cloud_from_arrays(result.sparse.points, result.sparse.colors)

    if args.output_point_cloud and point_cloud is not None:
        write_point_cloud(args.output_point_cloud, point_cloud)
        print(f"Wrote point cloud to {args.output_point_cloud}")

    if args.output_mesh and point_cloud is not None:
        mesh, _ = poisson_mesh_from_point_cloud(point_cloud, depth=pipeline.config.poisson_depth)
        write_mesh(args.output_mesh, mesh)
        print(f"Wrote mesh to {args.output_mesh}")

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.error(
            "a subcommand is required: extract-video, prepare-dataset, fill-poses, estimate-poses, or reconstruct"
        )
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
