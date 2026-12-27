import numpy as np
from scipy.spatial.transform import Rotation

import rig

STANDING = {"nose": (0, 0.12, 1.65), "neck": (0, 0, 1.5), "midHip": (0, 0, 0.95), "Ear": (0.08, 0, 1.68), "Shoulder": (0.19, 0, 1.45),
            "Elbow": (0.24, -0.02, 1.15), "Wrist": (0.25, 0.1, 0.9), "Hip": (0.1, 0, 0.93), "Knee": (0.11, 0.03, 0.5),
            "Ankle": (0.11, -0.02, 0.09), "Heel": (0.11, -0.08, 0.03), "BigToe": (0.09, 0.16, 0.02), "SmallToe": (0.15, 0.13, 0.02)}


def standing():
    """A man on his feet facing +y, his left towards -x."""
    side = {"l": -1, "r": 1}
    return np.array([STANDING[j] if j in STANDING else np.array(STANDING[j[1:]]) * (side[j[0]], 1, 1) for j in rig.USED], float)


def moved(j, seed=0, n=8):
    rng = np.random.default_rng(seed)
    turn = Rotation.random(n, rng=rng).as_matrix()
    return np.einsum("nxy,jy->njx", turn, j) + rng.normal(0, 5, (n, 1, 3)), turn


def test_axes_are_rotations_and_turn_with_the_body():
    j, turn = moved(standing())
    still = rig.segments(standing()[None])
    for name, (_, r) in rig.segments(j).items():
        np.testing.assert_allclose(np.linalg.det(r), 1, atol=1e-9)
        np.testing.assert_allclose(r, turn @ still[name][1], atol=1e-7, err_msg=name)


def test_the_chest_faces_where_he_faces():
    _, chest = rig.segments(standing()[None])["chest"]
    np.testing.assert_allclose(np.abs(chest[0, :, 2]), [0, 1, 0], atol=0.05)


def test_the_rig_learns_bones_that_ride_on_the_segments():
    j, _ = moved(standing(), n=40)
    j = j + np.random.default_rng(1).normal(0, 0.03, j.shape)
    seg, names = rig.segments(j), ["l_upleg", "c_head"]
    own = Rotation.from_euler("xyz", [20, -40, 70], degrees=True).as_matrix()
    turn = np.stack([seg["lThigh"][1] @ own, seg["head"][1] @ own], 1)
    at = np.stack([seg["lThigh"][0], seg["head"][0]], 1)
    bones, _ = rig.calibrate(j, turn, at, names)
    got, place = rig.place(bones, j)
    np.testing.assert_allclose(got, turn, atol=1e-6)
    np.testing.assert_allclose(place, at, atol=0.05)


def test_a_folded_trunk_is_not_a_pose():
    good, folded, missing = standing(), standing(), standing()
    folded[rig.USED.index("lShoulder")] = folded[rig.USED.index("rShoulder")]
    missing[0] = np.nan
    assert rig.whole(np.stack([good, folded, missing])).tolist() == [True, False, False]
