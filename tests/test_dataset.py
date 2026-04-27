from pathlib import Path

from photogrammetry.dataset import prepare_dataset_folder


def test_prepare_dataset_folder_copies_frames_and_intrinsics(tmp_path: Path) -> None:
    frames_source = tmp_path / "frames_source"
    frames_source.mkdir()
    (frames_source / "frame_0000.jpg").write_bytes(b"a")
    (frames_source / "frame_0001.jpg").write_bytes(b"b")

    intrinsics_source = tmp_path / "camera_intrinsics.json"
    intrinsics_source.write_text("{\"matrix\": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], \"distortion\": [], \"image_size\": [1, 1]}")

    dataset_root = tmp_path / "dataset_ready"
    result = prepare_dataset_folder(frames_source, dataset_root, intrinsics_source)

    assert result.frames_copied == 2
    assert (dataset_root / "frames" / "frame_0000.jpg").exists()
    assert (dataset_root / "frames" / "frame_0001.jpg").exists()
    assert (dataset_root / "intrinsics.json").exists()
    assert (dataset_root / "pose_manifest.csv").exists()
