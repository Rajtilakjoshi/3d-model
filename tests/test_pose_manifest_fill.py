from pathlib import Path

from photogrammetry.dataset import fill_pose_manifest


def test_fill_pose_manifest_linear_updates_rows(tmp_path: Path) -> None:
    manifest = tmp_path / "pose_manifest.csv"
    manifest.write_text(
        "frame_file,pose_name,x,y,z,yaw,pitch,roll,notes\n"
        "frame_0000.jpg,,,,,,,,pose to be assigned\n"
        "frame_0001.jpg,,,,,,,,pose to be assigned\n"
    )

    result = fill_pose_manifest(manifest, model="linear", step=0.1)
    text = manifest.read_text()

    assert result.rows_updated == 2
    assert "pose_0000" in text
    assert "0.100000" in text
    assert "auto-filled:linear" in text
