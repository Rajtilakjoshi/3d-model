from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import math
import shutil


@dataclass(frozen=True)
class DatasetPreparationResult:
    dataset_root: Path
    frames_directory: Path
    intrinsics_path: Path
    pose_manifest_path: Path
    frames_copied: int


@dataclass(frozen=True)
class PoseManifestFillResult:
    manifest_path: Path
    rows_updated: int


def prepare_dataset_folder(
    frames_source: str | Path,
    dataset_root: str | Path,
    intrinsics_source: str | Path,
    clear_existing: bool = False,
) -> DatasetPreparationResult:
    frames_source = Path(frames_source)
    dataset_root = Path(dataset_root)
    intrinsics_source = Path(intrinsics_source)

    if not frames_source.exists():
        raise FileNotFoundError(f"frames source does not exist: {frames_source}")
    if not intrinsics_source.exists():
        raise FileNotFoundError(f"intrinsics source does not exist: {intrinsics_source}")

    if clear_existing and dataset_root.exists():
        shutil.rmtree(dataset_root)

    dataset_root.mkdir(parents=True, exist_ok=True)
    frames_directory = dataset_root / "frames"
    frames_directory.mkdir(parents=True, exist_ok=True)

    copied = 0
    for image_path in sorted(frames_source.glob("*.jpg")):
        shutil.copy2(image_path, frames_directory / image_path.name)
        copied += 1

    intrinsics_path = dataset_root / "intrinsics.json"
    shutil.copy2(intrinsics_source, intrinsics_path)

    pose_manifest_path = dataset_root / "pose_manifest.csv"
    _write_pose_manifest(frames_directory.glob("*.jpg"), pose_manifest_path)

    readme_path = dataset_root / "README.md"
    if not readme_path.exists():
        readme_path.write_text(
            "# Dataset Ready\n\nThis folder contains frames, intrinsics, and a pose manifest template.\n"
        )

    return DatasetPreparationResult(
        dataset_root=dataset_root,
        frames_directory=frames_directory,
        intrinsics_path=intrinsics_path,
        pose_manifest_path=pose_manifest_path,
        frames_copied=copied,
    )


def _write_pose_manifest(frame_paths: list[Path] | tuple[Path, ...] | object, destination: Path) -> None:
    rows = []
    for frame_path in sorted(frame_paths):
        rows.append(
            {
                "frame_file": frame_path.name,
                "pose_name": "",
                "x": "",
                "y": "",
                "z": "",
                "yaw": "",
                "pitch": "",
                "roll": "",
                "notes": "pose to be assigned",
            }
        )

    with destination.open("w", newline="") as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=["frame_file", "pose_name", "x", "y", "z", "yaw", "pitch", "roll", "notes"],
        )
        writer.writeheader()
        writer.writerows(rows)


def fill_pose_manifest(
    manifest_path: str | Path,
    model: str = "linear",
    step: float = 0.05,
    radius: float = 1.0,
    z_value: float = 0.0,
    pitch_value: float = 0.0,
    roll_value: float = 0.0,
) -> PoseManifestFillResult:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest does not exist: {manifest_path}")

    with manifest_path.open("r", newline="") as file_handle:
        reader = csv.DictReader(file_handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    if not fieldnames:
        raise ValueError("manifest appears empty or invalid")

    normalized_model = model.lower().strip()
    if normalized_model not in {"linear", "circle"}:
        raise ValueError("model must be one of: linear, circle")

    total = len(rows)
    for index, row in enumerate(rows):
        if normalized_model == "linear":
            x = index * step
            y = 0.0
            yaw = 0.0
        else:
            angle = (2.0 * math.pi * index) / max(total, 1)
            x = radius * math.cos(angle)
            y = radius * math.sin(angle)
            yaw = math.degrees(angle + math.pi)

        row["pose_name"] = f"pose_{index:04d}"
        row["x"] = f"{x:.6f}"
        row["y"] = f"{y:.6f}"
        row["z"] = f"{z_value:.6f}"
        row["yaw"] = f"{yaw:.6f}"
        row["pitch"] = f"{pitch_value:.6f}"
        row["roll"] = f"{roll_value:.6f}"
        row["notes"] = f"auto-filled:{normalized_model}"

    with manifest_path.open("w", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return PoseManifestFillResult(manifest_path=manifest_path, rows_updated=total)