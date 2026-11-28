from types import SimpleNamespace

import numpy as np
from PIL import Image

from recon3d.objects.assign import assign_structure
from recon3d.objects.structure import Room, Wall
from recon3d.objects.thumbs import crop_thumbnail


def test_structure_assignment_fills_only_unassigned_gaussians_in_order():
    wall = Wall(1, np.array([1.0, 0.0, 0.0]), 2.0, np.array([0.0, 0.0, 1.0]), (-2.0, 2.0, 0.0, 2.6))  # x = -2
    room = Room(0.0, 2.6, [wall])
    door = SimpleNamespace(bbox_min=np.array([-2.1, 0.0, -0.5]), bbox_max=np.array([-1.9, 2.0, 0.5]))  # a door's box in the wall
    positions = np.array(
        [
            [0.0, 0.02, 0.0],  # on the floor
            [0.0, 2.58, 0.0],  # on the ceiling
            [-1.98, 1.5, 1.5],  # on the wall, outside the door's bbox
            [-1.98, 1.0, 0.0],  # on the wall, inside the door's bbox -> door, not wall
            [0.0, 1.3, 0.0],  # mid-air: nothing
            [0.0, 0.02, 0.5],  # on the floor but already assigned to object 7 -> untouched
        ]
    )
    ids = np.zeros(len(positions), dtype=np.uint16)
    ids[5] = 7
    out, created = assign_structure(positions, room, ids, first_id=10, openings=[(13, door)])
    # created: floor 10, ceiling 11, wall 12 (openings keep the id they were given)
    assert created == [10, 11, 12]
    assert out.tolist() == [10, 11, 12, 13, 0, 7]


def test_structure_assignment_without_floor_or_walls():
    positions = np.array([[0.0, 0.0, 0.0]])
    out, created = assign_structure(positions, Room(None, None, []), np.zeros(1, np.uint16), first_id=1, openings=[])
    assert created == [] and out.tolist() == [0]


def test_crop_thumbnail_pads_and_limits_long_side():
    img = Image.new("RGB", (1920, 1080))
    t = crop_thumbnail(img, (900, 500, 1100, 600))  # 200x100 box -> padded 260x130 -> long side 256
    assert max(t.size) == 256 and abs(t.size[0] / t.size[1] - 2.0) < 0.05
    edge = crop_thumbnail(img, (1800, 1000, 1920, 1080))  # clipped at the image border, still an image
    assert edge.size[0] > 0 and edge.size[1] > 0


def test_structure_assignment_keeps_instance_ids_and_accepts_instances_as_openings():
    """v3: object ids come from the 3D clusters and are written before the structure pass; a Gaussian
    2 cm above the floor that belongs to instance 3 stays 3, an unassigned one becomes the floor's."""
    from recon3d.objects.cluster import Instance

    room = Room(0.0, None, [])
    positions = np.array([[0.0, 0.02, 0.0], [1.0, 0.02, 0.0], [0.0, 1.0, 0.0]])
    ids = np.array([3, 0, 0], np.uint16)
    door = Instance(cid=9, gaussian_idx=np.zeros(0, np.int64), center=np.zeros(3), bbox_min=np.array([-1.0, 0, -1]), bbox_max=np.array([1.0, 2.0, 1.0]), size_lwh=(1, 1, 2))
    out, created = assign_structure(positions, room, ids, first_id=10, openings=[(9, door)])
    assert out.tolist() == [3, 10, 0] and created == [10]  # no walls -> the "door" bbox claims nothing
