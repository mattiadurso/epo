"""clip_points_to_cameras: the bound scales with the scene, not with the camera rig alone."""

import numpy as np
import pycolmap

from epo.helpers.reconstruction import clip_points_to_cameras


def _scene(centres, points):
    """A track-less model: one pinhole camera per centre, looking down +z."""
    rec = pycolmap.Reconstruction()
    rec.add_camera(
        pycolmap.Camera(
            model="PINHOLE", width=100, height=100, params=[50, 50, 50, 50], camera_id=1
        )
    )
    rig = pycolmap.Rig(rig_id=1)
    rig.add_ref_sensor(pycolmap.sensor_t(pycolmap.SensorType.CAMERA, 1))
    rec.add_rig(rig)
    for i, c in enumerate(centres, start=1):
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(), -np.asarray(c, float))
        frame = pycolmap.Frame(frame_id=i, rig_id=1, rig_from_world=pose)
        frame.add_data_id(
            pycolmap.data_t(pycolmap.sensor_t(pycolmap.SensorType.CAMERA, 1), i)
        )
        rec.add_frame(frame)
        rec.add_image(
            pycolmap.Image(name=f"{i}.jpg", camera_id=1, image_id=i, frame_id=i)
        )
    for p in points:
        rec.add_point3D(np.asarray(p, float), pycolmap.Track(), np.zeros(3, np.uint8))
    return rec


def test_close_cameras_keep_the_scene_they_look_at():
    """Seven cameras 0.2 apart looking at a wall 1 away (ETH3D door): the rig radius alone cut the wall."""
    centres = [(x, 0, 0) for x in np.linspace(-0.2, 0.2, 7)]
    wall = [
        (x, y, 1.0)
        for x in np.linspace(-0.8, 0.8, 9)
        for y in np.linspace(-0.8, 0.8, 9)
    ]
    rec = _scene(centres, wall)
    assert clip_points_to_cameras(rec) == 0
    assert rec.num_points3D() == len(wall)


def test_a_far_tail_is_still_dropped():
    centres = [(x, 0, 0) for x in np.linspace(-0.2, 0.2, 7)]
    wall = [
        (x, y, 1.0)
        for x in np.linspace(-0.8, 0.8, 9)
        for y in np.linspace(-0.8, 0.8, 9)
    ]
    rec = _scene(centres, wall + [(0, 0, 50.0), (0, 0, 80.0)])
    assert clip_points_to_cameras(rec) == 2
    assert rec.num_points3D() == len(wall)
