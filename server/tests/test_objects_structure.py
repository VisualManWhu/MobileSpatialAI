import numpy as np

from recon3d.objects import structure
from recon3d.objects.structure import Room, Wall, fit_room

# A 4 x 5 m room, floor y = 0, ceiling y = 2.6; cameras at y = 1.4 inside.
X0, X1, Z0, Z1, CEIL = -2.0, 2.0, -2.5, 2.5, 2.6


def _grid(a0, a1, b0, b1, step=0.05):
    a, b = np.meshgrid(np.arange(a0, a1, step), np.arange(b0, b1, step), indexing="ij")
    return a.ravel(), b.ravel()


def box_room(floor=True, ceiling=True, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    x, z = _grid(X0, X1, Z0, Z1)
    if floor:
        parts.append(np.stack([x, np.zeros_like(x), z], 1))
    if ceiling:
        parts.append(np.stack([x, np.full_like(x, CEIL), z], 1))
    x, y = _grid(X0, X1, 0.0, CEIL)
    parts.append(np.stack([x, y, np.full_like(x, Z0)], 1))
    parts.append(np.stack([x, y, np.full_like(x, Z1)], 1))
    z, y = _grid(Z0, Z1, 0.0, CEIL)
    parts.append(np.stack([np.full_like(z, X0), y, z], 1))
    parts.append(np.stack([np.full_like(z, X1), y, z], 1))
    pts = np.concatenate(parts)
    pts += rng.normal(0, 0.005, pts.shape)
    noise = rng.uniform([X0 + 0.3, 0.3, Z0 + 0.3], [X1 - 0.3, CEIL - 0.3, Z1 - 0.3], (500, 3))
    return np.concatenate([pts, noise])


CAMS = np.array([[0.0, 1.4, 0.0], [1.0, 1.4, -1.0], [-1.0, 1.4, 1.0]])


def test_fit_room_finds_floor_ceiling_and_four_walls():
    room = fit_room(box_room(), CAMS)
    assert abs(room.floor_y) < 0.02
    assert abs(room.ceiling_y - CEIL) < 0.02
    assert len(room.walls) == 4
    centre = np.array([0.0, 1.3, 0.0])
    for w in room.walls:
        assert abs(np.linalg.norm(w.normal) - 1) < 1e-6 and abs(w.normal[1]) < 0.1
        # the normal points into the room: moving from the wall towards the centre goes along it
        on_wall = -w.d * w.normal
        assert np.dot(centre - on_wall, w.normal) > 0
        u0, u1, y0, y1 = w.extent
        assert u1 - u0 > 3.5 and y0 < 0.1 and y1 > CEIL - 0.1


def test_no_floor_in_view_yields_none():
    room = fit_room(box_room(floor=False), CAMS)
    assert room.floor_y is None and len(room.walls) == 4 and room.ceiling_y is not None


def test_inside_xz_margin():
    room = fit_room(box_room(), CAMS)
    p = np.array([[0.0, 1.0, 0.0], [X1 + 0.5, 1.0, 0.0], [X1 + 0.2, 1.0, 0.0]])
    inside = room.inside_xz(p, margin_m=0.3)
    assert inside.tolist() == [True, False, True]
    assert Room(None, None, []).inside_xz(p, 0.3).tolist() == [True, True, True]
    assert room.to_json()["floor_y"] is not None and len(room.to_json()["walls"]) == 4


def test_wall_distance_is_signed_metres():
    room = fit_room(box_room(), CAMS)
    w = max(room.walls, key=lambda w: w.normal[0])  # the x = X0 wall, normal +x
    d = room.wall_distance(np.array([[X0 + 0.5, 1.0, 0.0], [X0 - 0.2, 1.0, 0.0]]), w)
    assert abs(d[0] - 0.5) < 0.05 and abs(d[1] + 0.2) < 0.05


def test_module_constants():
    assert structure.DEFAULT_INLIER_M == 0.03


def test_vertical_fit_never_turns_into_a_horizontal_plane():
    """A 1.6 m² table top sits below the floor-area threshold; the wall RANSAC must not adopt it after
    refinement (review finding #5): every wall normal stays horizontal."""
    pts = box_room()
    x, z = _grid(-0.6, 0.6, -0.7, 0.7, step=0.03)  # 1.68 m² at y = 0.75
    pts = np.concatenate([pts, np.stack([x, np.full_like(x, 0.75), z], 1)])
    room = fit_room(pts, CAMS)
    assert abs(room.floor_y) < 0.02
    for w in room.walls:
        assert abs(w.normal[1]) < 0.05


def test_inside_xz_only_counts_walls_the_point_faces():
    """An L-shaped room: a wall's infinite plane must not condemn points beyond the wall's own extent
    (review finding #6)."""
    short = Wall(1, np.array([1.0, 0.0, 0.0]), 0.0, np.array([0.0, 0.0, 1.0]), (0.0, 2.0, 0.0, 2.6))  # x = 0, only for z in [0, 2]
    far = Wall(2, np.array([-1.0, 0.0, 0.0]), 4.0, np.array([0.0, 0.0, 1.0]), (-3.0, 3.0, 0.0, 2.6))  # x = 4
    room = Room(0.0, None, [short, far])
    p = np.array([[-1.0, 1.0, 1.0], [-1.0, 1.0, -2.0], [5.0, 1.0, 0.0]])
    # behind the short wall within its extent -> out; behind its plane but past its end -> in; behind the far wall -> out
    assert room.inside_xz(p, 0.3).tolist() == [False, True, False]


# --- real-data findings (A6000 run on the 12 x 24 m office, 2026-11-09) ---


def big_room(drift_per_m=0.0, floor=True, seed=0):
    """12 x 24 m room, ceiling 2.6 m above the floor; the floor (and ceiling) rise by drift_per_m along z,
    like a long ARCore trajectory whose height drifts."""
    rng = np.random.default_rng(seed)
    parts = []
    x, z = _grid(0.0, 12.0, 0.0, 24.0, step=0.06)
    if floor:
        parts.append(np.stack([x, drift_per_m * z, z], 1))
    parts.append(np.stack([x, 2.6 + drift_per_m * z, z], 1))
    for z0 in (0.0, 24.0):
        xx, yy = _grid(0.0, 12.0, 0.0, 2.6, step=0.06)
        parts.append(np.stack([xx, yy + drift_per_m * z0, np.full_like(xx, z0)], 1))
    for x0 in (0.0, 12.0):
        zz, yy = _grid(0.0, 24.0, 0.0, 2.6, step=0.06)
        parts.append(np.stack([np.full_like(zz, x0), yy + drift_per_m * zz, zz], 1))
    pts = np.concatenate(parts)
    return pts + rng.normal(0, 0.01, pts.shape)


BIG_CAMS = np.array([[6.0, 1.4, z] for z in np.linspace(2, 22, 11)])


def test_large_room_keeps_its_walls():
    """Every 3 cm horizontal slice through 72 m of wall holds > 2 m2 of points; such slices are not
    planes and must not swallow the walls (first A6000 run: 0 walls)."""
    room = fit_room(big_room(), BIG_CAMS, voxel_m=0.06)
    assert abs(room.floor_y) < 0.05 and abs(room.ceiling_y - 2.6) < 0.05
    assert len(room.walls) == 4
    lengths = sorted(round(w.extent[1] - w.extent[0]) for w in room.walls)
    assert lengths == [12, 12, 24, 24]


def test_large_room_without_floor_has_no_floor():
    room = fit_room(big_room(floor=False), BIG_CAMS, voxel_m=0.06)
    assert room.floor_y is None and len(room.walls) == 4


def test_floor_at_follows_a_drifting_floor():
    """Over 24 m the reconstructed floor drifted 30 cm; support tests need the local floor height."""
    room = fit_room(big_room(drift_per_m=0.0125), BIG_CAMS + np.array([0, 0.15, 0]), voxel_m=0.06)
    near = room.floor_at(np.array([[6.0, 9.9, 1.5]]))[0]
    far = room.floor_at(np.array([[6.0, 9.9, 22.5]]))[0]
    assert abs(near - 0.0125 * 1.5) < 0.05 and abs(far - 0.0125 * 22.5) < 0.05
    assert abs(room.ceiling_at(np.array([[6.0, 0.0, 22.5]]))[0] - (2.6 + 0.0125 * 22.5)) < 0.05
    # outside the mapped cells -> the global value; no floor -> NaN
    assert abs(room.floor_at(np.array([[500.0, 0.0, 500.0]]))[0] - room.floor_y) < 1e-9
    assert np.isnan(Room(None, None, []).floor_at(np.array([[0.0, 0.0, 0.0]]))[0])


# --- v3: structure fitted on the Gaussian centres (spec 2026-11-28 §3.1) ---


def test_gaussian_points_filters_by_opacity_and_dedups():
    from recon3d.objects.structure import gaussian_points

    means = np.array([[0, 0, 0], [0.001, 0, 0], [1, 1, 1], [2, 2, 2]], dtype=np.float32)
    opac = np.array([0.9, 0.9, 0.5, 0.1], dtype=np.float32)
    pts = gaussian_points(means, opac, min_opacity=0.3, voxel_m=0.03)
    assert pts.dtype == np.float32 and len(pts) == 2  # the two near-identical points collapse, the faint one is dropped
    big = gaussian_points(np.random.default_rng(0).uniform(-5, 5, (50_000, 3)).astype(np.float32), np.ones(50_000), max_points=1000)
    assert len(big) == 1000


def test_table_top_is_not_the_floor():
    """A 1.5 x 0.8 m table top at 0.75 m sits below the cameras like a floor would; the floor is the
    lowest qualifying peak and the table is far too small to qualify on its own."""
    x, z = _grid(-0.75, 0.75, -0.4, 0.4, step=0.03)
    table = np.stack([x, np.full_like(x, 0.75), z], 1)
    room = fit_room(np.concatenate([box_room(), table]), CAMS)
    assert abs(room.floor_y) < 0.02 and len(room.walls) == 4
    room_no_floor = fit_room(np.concatenate([box_room(floor=False), table]), CAMS)
    assert room_no_floor.floor_y is None


def test_corridor_with_many_wall_segments_is_capped_at_eight_walls():
    rng = np.random.default_rng(1)
    parts = []
    for i in range(12):  # 12 short, offset wall segments along z, each 1.8 m long
        z0 = i * 2.0
        x0 = 0.0 if i % 2 == 0 else 0.6
        zz, yy = _grid(z0, z0 + 1.8, 0.0, 2.6, step=0.05)
        parts.append(np.stack([np.full_like(zz, x0), yy, zz], 1))
    x, z = _grid(-1, 3, 0, 24, step=0.06)
    parts.append(np.stack([x, np.zeros_like(x), z], 1))
    pts = np.concatenate(parts) + rng.normal(0, 0.005, (sum(len(p) for p in parts), 3))
    room = fit_room(pts, np.array([[1.5, 1.4, z] for z in (4.0, 12.0, 20.0)]))
    assert abs(room.floor_y) < 0.03
    assert 1 <= len(room.walls) <= 8


def test_outdoor_like_cloud_has_no_walls_and_everything_is_inside():
    rng = np.random.default_rng(2)
    ground_x, ground_z = _grid(-6, 6, -6, 6, step=0.08)
    ground = np.stack([ground_x, np.zeros_like(ground_x), ground_z], 1)
    bushes = rng.uniform([-6, 0, -6], [6, 1.5, 6], (3000, 3))
    room = fit_room(np.concatenate([ground, bushes]), np.array([[0.0, 1.5, 0.0], [3.0, 1.5, 3.0]]))
    assert room.walls == []
    assert room.inside_xz(np.array([[50.0, 0.0, 50.0]]), 0.3).all()


def test_short_vertical_strips_are_not_walls():
    """A 1 m wide cabinet side is vertical and planar but shorter than wall_min_len_m."""
    rng = np.random.default_rng(3)
    x, z = _grid(-3, 3, -3, 3, step=0.05)
    floor = np.stack([x, np.zeros_like(x), z], 1)
    zz, yy = _grid(0.0, 1.0, 0.0, 2.0, step=0.03)
    strip = np.stack([np.full_like(zz, 1.0), yy, zz], 1)
    pts = np.concatenate([floor, strip]) + rng.normal(0, 0.004, (len(floor) + len(strip), 3))
    room = fit_room(pts, np.array([[0.0, 1.4, 0.0]]))
    assert room.walls == []


def test_partition_with_cameras_on_both_sides_is_not_a_wall():
    """A row of desks / a glass partition through the office is a long vertical plane, but the camera
    path crosses it; a room wall has every camera on one side (lab run 11-28 found six such planes)."""
    rng = np.random.default_rng(4)
    x, y = _grid(X0, X1, 0.0, CEIL)
    partition = np.stack([x, y, np.zeros_like(x)], 1)  # z = 0, through the middle of the 4 x 5 m room
    pts = np.concatenate([box_room(), partition + rng.normal(0, 0.005, partition.shape)])
    cams = np.array([[0.0, 1.4, -1.5], [0.0, 1.4, 1.5], [1.0, 1.4, -1.0], [-1.0, 1.4, 1.0]])
    room = fit_room(pts, cams)
    assert len(room.walls) == 4
    assert all(abs(w.d) > 1.5 for w in room.walls)  # the real walls are 2 and 2.5 m from the origin
    assert room.encloses(cams)
    # a room whose "walls" leave the cameras outside is not trusted
    bogus = Room(0.0, None, [Wall(1, np.array([0.0, 0.0, 1.0]), -5.0, np.array([1.0, 0.0, 0.0]), (-2, 2, 0, 2.6)),
                             Wall(2, np.array([0.0, 0.0, 1.0]), -6.0, np.array([1.0, 0.0, 0.0]), (-2, 2, 0, 2.6))])
    assert not bogus.encloses(cams)
    assert not Room(0.0, None, []).encloses(cams)
