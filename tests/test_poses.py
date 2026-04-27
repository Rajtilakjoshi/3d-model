from photogrammetry.models import CameraPose
from photogrammetry.poses import parse_pose_from_filename


def test_parse_pose_from_filename_supports_translation_and_two_angles() -> None:
    pose = parse_pose_from_filename("IMG_1_2_3_90_15.jpg")

    assert isinstance(pose, CameraPose)
    assert pose.translation.tolist() == [1.0, 2.0, 3.0]
    assert pose.rotation.shape == (3, 3)


def test_parse_pose_from_filename_rejects_missing_metadata() -> None:
    try:
        parse_pose_from_filename("IMG_1_2.jpg")
    except ValueError as exc:
        assert "five numeric tokens" in str(exc)
    else:
        raise AssertionError("expected a ValueError")
