"""Move a rigged body straight from SkillCorner's joints, with no fitting.

Each bone copies the turn of one body segment, or of a point between two, plus a constant learnt
once from bodies that were fitted (make_body.py). js/pitch.js repeats `segments` and `place`.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = ("nose", "neck", "lEye", "rEye", "lEar", "rEar", "lShoulder", "rShoulder", "lElbow", "rElbow", "lWrist",
          "rWrist", "lThumb", "rThumb", "lPinky", "rPinky", "midHip", "lHip", "rHip", "lKnee", "rKnee", "lAnkle",
          "rAnkle", "lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe")
USED = tuple(j for j in JOINTS if not j.endswith(("Eye", "Thumb", "Pinky")))
FEET = [USED.index(j) for j in ("lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe")]
_LIMBS = [(f"{s}{a}", f"{s}{b}") for s in "lr" for a, b in (
    ("Shoulder", "Elbow"), ("Elbow", "Wrist"), ("Hip", "Knee"), ("Knee", "Ankle"), ("Heel", "BigToe"))] + [
    ("nose", "lEar"), ("neck", "midHip"), ("lShoulder", "rShoulder")]
_SHORTEST = np.array([0.03] * (len(_LIMBS) - 2) + [0.25, 0.18])  # metres

unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def axes(along, side):
    """A segment's axes as the columns of a rotation: across, along, and out of the two."""
    y = unit(along)
    z = unit(np.cross(side, y))
    return np.stack([np.cross(y, z), y, z], -1)


def segments(j) -> dict:
    """Origin and axes of every body segment, from the USED joints (..., joint, xyz)."""
    p = {n: j[..., i, :] for i, n in enumerate(USED)}
    up, across = p["neck"] - p["midHip"], p["lHip"] - p["rHip"]
    ears = (p["lEar"] + p["rEar"]) / 2
    out = {"pelvis": (p["midHip"], axes(up, across)), "chest": (p["neck"], axes(up, p["lShoulder"] - p["rShoulder"])),
           "head": (ears, axes(p["nose"] - ears, p["lEar"] - p["rEar"]))}
    ahead = out["chest"][1][..., 2]
    for s in "lr":
        g = lambda n: p[s + n]
        upper, fore, shin = g("Elbow") - g("Shoulder"), g("Wrist") - g("Elbow"), g("Ankle") - g("Knee")
        toes = (g("BigToe") + g("SmallToe")) / 2
        foot, bend = toes - g("Heel"), np.cross(unit(upper), unit(fore))  # a straight arm has no bend: lean on the chest
        inward = (g("BigToe") - g("SmallToe")) * (-1 if s == "l" else 1)
        out |= {s + "Collar": (p["neck"], axes(g("Shoulder") - p["neck"], up)),
                s + "Upper": (g("Shoulder"), axes(upper, bend + 0.15 * np.cross(unit(upper), ahead))),
                s + "Fore": (g("Elbow"), axes(fore, bend + 0.15 * np.cross(unit(fore), ahead))),
                s + "Thigh": (g("Hip"), axes(g("Knee") - g("Hip"), across)),
                s + "Shin": (g("Knee"), axes(shin, np.cross(foot, shin))),
                s + "Foot": (g("Ankle"), axes(foot, np.cross(foot, shin))),
                s + "Sole": (toes, axes(foot, inward))}
        out[s + "Wrist"] = (g("Wrist"), out[s + "Fore"][1])
    return out


def between(a, b, u):
    """The rotation a share `u` of the way from a to b."""
    step = Rotation.from_matrix((np.swapaxes(a, -1, -2) @ b).reshape(-1, 3, 3)).as_rotvec() * u
    return a @ Rotation.from_rotvec(step).as_matrix().reshape(a.shape)


def whole(j) -> np.ndarray:
    """Poses with every joint, no limb folded into a point and a trunk of a man's size."""
    i = np.array([[USED.index(a), USED.index(b)] for a, b in _LIMBS])
    limb = np.linalg.norm(j[..., i[:, 0], :] - j[..., i[:, 1], :], axis=-1)
    return np.isfinite(j).all((-1, -2)) & (np.nan_to_num(limb) > _SHORTEST).all(-1)


def _near(bone: str) -> tuple[list, list]:
    """The segments a bone may follow, by its name: for its turn (pairs to go between) and its place."""
    s = bone[0]
    if bone == "root" or "spine" in bone:
        return [("pelvis", "chest")], ["pelvis", "chest"]
    if "neck" in bone or "head" in bone:
        return [("chest", "head")], ["chest", "head"]
    if "upleg" in bone:
        return [("pelvis", s + "Thigh")], [s + "Thigh", "pelvis"]
    if "lowleg" in bone or "talocrural" in bone:
        return [(s + "Shin", s + "Foot")], [s + "Shin"]
    if "subtalar" in bone or "ball" in bone:
        return [(s + "Foot", s + "Sole")], [s + "Foot", s + "Sole"]
    if "clavicle" in bone or "uparm" in bone:
        return [("chest", s + "Collar"), ("chest", s + "Upper"), (s + "Collar", s + "Upper")], ["chest", s + "Collar", s + "Upper"]
    return [(s + "Upper", s + "Fore")], [s + "Upper", s + "Fore", s + "Wrist"]


def calibrate(j, turn, at, names) -> tuple[list[dict], float]:
    """Each bone's segments and constants, from fitted bodies: joints (n, USED, 3), and the turn
    (n, bone, 3, 3) and place (n, bone, 3) of their bones. Also how high the body stands when its
    joints' lowest foot is at zero."""
    seg, rig, shift = segments(j), [], np.zeros((len(j), 3))
    miss = lambda m: np.median(np.linalg.norm(Rotation.from_matrix(m).as_rotvec(), axis=-1))
    for k, name in enumerate(names):
        best = (np.inf,)
        for a, b in _near(name)[0]:
            for u in (0, 0.25, 0.5, 0.75, 1):
                r = between(seg[a][1], seg[b][1], u)
                own = Rotation.from_matrix(np.swapaxes(r, -1, -2) @ turn[:, k]).mean().as_matrix()
                best = min(best, (miss(np.swapaxes(r @ own, -1, -2) @ turn[:, k]), a, b, u, own), key=lambda t: t[0])
        rig.append(dict(zip(("a", "b", "u", "turn"), best[1:])))
    for _ in range(4):  # a fitted body stands on the tracked point, a little off its joints: leave that shift out
        left = np.zeros_like(at)
        for k, name in enumerate(names):
            best = (np.inf,)
            for s in _near(name)[1]:
                own = np.einsum("nyx,ny->nx", seg[s][1], at[:, k] - shift - seg[s][0])
                mid = np.median(own, 0)
                best = min(best, (np.median(np.linalg.norm(own - mid, axis=1)), s, mid), key=lambda t: t[0])
            rig[k] |= {"on": best[1], "off": best[2]}
            left[:, k] = at[:, k] - seg[best[1]][0] - np.einsum("nxy,y->nx", seg[best[1]][1], best[2])
        shift = np.median(left, 1)
    return rig, float(np.median(shift[:, 2] + j[:, FEET, 2].min(1)))


def place(rig, j) -> tuple[np.ndarray, np.ndarray]:
    """Turn and place of every bone for poses j."""
    seg = segments(j)
    turn = np.stack([between(seg[b["a"]][1], seg[b["b"]][1], b["u"]) @ b["turn"] for b in rig], 1)
    at = np.stack([seg[b["on"]][0] + np.einsum("nxy,y->nx", seg[b["on"]][1], b["off"]) for b in rig], 1)
    return turn, at
