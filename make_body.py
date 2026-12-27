"""The body every player wears and how it follows the joints, into data/body.js.

    python make_body.py 1925299 39660 39735      # match, first and last tracking frame to learn from

Runs in an environment of its own: Python 3.12 with trackviz and its `avatars` extra, which fits
Meta's MHR body to SkillCorner's pose, and TRACKVIZ_DATA pointing at SkillCorner's open data. The
fit takes about an hour on a CPU and is done once: rig.py learns from it to skip it afterwards.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from trackviz import avatar, kit, pose, strides
from trackviz.io import skillcorner as sc
from trackviz.viewer import Window, data as viewer

import rig

HERE = Path(__file__).parent


def fit(match, w: Window, device="cpu"):
    """Every player's body on every pose frame of the window, and the ball between their touches."""
    av = kit.dress(avatar.Avatar.build(device))
    return av, viewer.window_data(
        w, match, av, sc.read_events(w.match_id), sc.read_phases(w.match_id), pose.load_joints(w.match_id),
        library=strides.Library.load([w.match_id]))


def merge_still_joints(world, rest, parent, index, weight, position, normal):
    """Drop the joints that never move against an ancestor (curled fingers, mostly): their part of
    the mesh is baked into it. Returns the kept joints and the mesh as they skin it."""
    top = {}
    for j in np.unique(index[weight > 0]):
        top[j], a = j, parent[j]
        while a >= 0:
            rel = np.linalg.inv(world[:, a]) @ world[:, j]
            if np.abs(rel - rel[0]).max() > 2e-3:
                break
            top[j], a = a, parent[a]
    kept = sorted(set(top.values()))
    bake = np.tile(np.eye(4), (len(parent), 1, 1))
    for j, a in top.items():
        bake[j] = rest[a] @ np.linalg.inv(world[0, a]) @ world[0, j] @ np.linalg.inv(rest[j])
    b = np.einsum("vi,vixy->vxy", weight, bake[index])
    position = np.einsum("vxy,vy->vx", b[:, :3], np.c_[position, np.ones(len(position))])
    normal = np.einsum("vxy,vy->vx", b[:, :3, :3], normal)
    dense = np.zeros((len(position), len(kept)))
    slot = np.zeros(len(parent), int)
    slot[list(top)] = [kept.index(a) for a in top.values()]
    np.add.at(dense, (np.arange(len(position))[:, None], slot[index]), weight)
    index = np.argsort(-dense, 1)[:, :4]
    weight = np.take_along_axis(dense, index, 1)
    return kept, position, rig.unit(normal), index, weight / weight.sum(1, keepdims=True)


def flat(a: np.ndarray) -> str:
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 9, mtime=0)).decode()


def pack(match, w: Window, av, win: dict) -> dict:
    motion, n = win["motion"], len(win["order"])
    world = np.concatenate([av.forward(motion[i:i + 256]).cpu().numpy() for i in range(0, len(motion), 256)]).astype(float)
    rest, mesh = av.rest.cpu().numpy().astype(float), av.mesh()
    kept, position, normal, index, weight = merge_still_joints(
        world, rest, av.parent, mesh["index"].astype(int), mesh["weight"] / 255, mesh["position"], mesh["normal"])
    names, bind = [av.names[k] for k in kept], rest[kept]
    turn = world[:, kept, :3, :3] @ bind[:, :3, :3].transpose(0, 2, 1)
    at = world[:, kept][..., :3, 3]

    found = pose.load_joints(w.match_id)
    found = found[found.pose_frame_id.between(w.p0, w.p0 + w.p - 1) & found.player_id.isin(win["order"])]
    row = (found.pose_frame_id - w.p0) * n + found.player_id.map({p: i for i, p in enumerate(win["order"])})
    j = np.full((w.p * n, len(rig.USED), 3), np.nan)
    j[row] = found[[f"{u}_{a}" for u in rig.USED for a in "xyz"]].to_numpy(float).reshape(-1, len(rig.USED), 3)
    ok = rig.whole(j) & win["measured"].astype(bool).ravel()
    learn = ok & (np.arange(len(j)) // n // 20 % 2 == 0)  # every other 0.8 s; the rest is the check
    bones, floor = rig.calibrate(j[learn], turn[learn], at[learn], names)
    check(bones, j[ok & ~learn], turn[ok & ~learn], at[ok & ~learn], bind[:, :3, 3], position, index, weight)

    head = av.names.index("c_head")
    eyes = rest[[av.names.index(e) for e in ("l_eye", "r_eye")], :3, 3].mean(0)
    regions = io.BytesIO()
    Image.fromarray(kit.regions(av)).save(regions, "PNG", optimize=True)
    quat = lambda r: np.round(rig.Rotation.from_matrix(r).as_quat(), 5).tolist()
    return {
        "joints": list(rig.USED), "floor": round(floor, 4), "names": names, "head": kept.index(head),
        "bind": np.round(bind[:, :3, 3], 5).tolist(),
        "rig": [b | {"turn": quat(b["turn"]), "off": np.round(b["off"], 5).tolist()} for b in bones],
        "eyes": np.round(eyes, 4).tolist(), "numbers": kit.numbers(av),
        "regions": base64.b64encode(regions.getvalue()).decode(), "region_names": list(kit.REGIONS),
        "mesh": {"position": flat(position.astype(np.float32)), "normal": flat(np.rint(normal * 127).astype(np.int8)),
                 "uv": flat(np.rint(mesh["uv"] * 65535).astype(np.uint16)),
                 "index": flat(index.astype(np.uint8)), "weight": flat(np.rint(weight * 255).astype(np.uint8)),
                 "faces": flat(mesh["faces"].astype(np.uint32))}}


def check(bones, j, turn, at, bind, position, index, weight) -> None:
    """How far the skin moved from the joints is from the fitted one, on the frames kept aside."""
    some = np.arange(0, len(position), 23)
    away, index, weight = position[some][:, None] - bind[index[some]], index[some], weight[some]
    skin = lambda r, p: np.einsum("vk,nvkx->nvx", weight, np.einsum("nvkxy,vky->nvkx", r[:, index], away) + p[:, index])
    d = skin(*rig.place(bones, j[::7])) - skin(turn[::7], at[::7])
    d -= np.median(d, 1, keepdims=True)
    miss = np.linalg.norm(d, axis=-1) * 100
    print(f"skin against the fit, {len(j[::7])} bodies: median {np.median(miss):.1f} cm, p90 {np.quantile(miss, 0.9):.1f} cm")


if __name__ == "__main__":
    match_id, first, last = map(int, sys.argv[1:4])
    window, sheet = Window(match_id, first, last), sc.read_match(match_id)
    body = pack(sheet, window, *fit(sheet, window))
    text = "const BODY=" + json.dumps(body, separators=(",", ":")) + ";\n"
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data/body.js").write_text(text, encoding="utf-8", newline="\n")
    print(f"data/body.js: {len(text) / 1e6:.1f} MB, {len(body['names'])} bones")
