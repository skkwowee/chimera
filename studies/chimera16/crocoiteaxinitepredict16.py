"""Forecast reappearance one sample ahead. Only use the observer
trajectory through the preceding frame and the rival at last sight."""

from pathlib import Path

import numpy as np
from crocoiteaxinitecast16 import FILE as CAST
from crocoiteaxinitecast16 import (
    GRID,
    POINTS,
    RAW,
    ROOT,
    TriangleMesh,
    cast,
    clouds,
    degrees,
    development,
    rotate,
    rtcore_scene,
    sample,
)
from crocoitebondscore16 import OUT
from crocoiteeuclasechoice16 import wrap

FILE = ROOT / "crocoiteaxinitepredict-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(CAST) as c, np.load(GRID) as a, np.load(RAW) as b:
        before = c["active"][:, 1:8] & ~(c["truth"][:, 1:8].cumsum(1) > 0)
        h, j = np.where(before)
        j += 1
        s = c["s"]
        q = c["q"][h]
        u = c["u"][h]
        v = c["v"][h]
        k = c["j"][h] + j
        off = c["off"][h, j]
        obs = b["x"][q, k, u]
        prev = b["x"][q, k - 1, u]
        ix = a["index"][h]
        origin = a["now"][ix]
        speed = a["speed"][ix]
        yaw = a["yaw"][ix]
        truth = c["truth"][h, j + 1]
        gone = ~c["active"][h, j + 1]
        history = c["seen"][h, :, :25]
        history &= np.arange(9)[None, :, None] <= j[:, None, None]
        history[:, 0] = False
        count = history.sum(1)
        last = history[np.arange(len(j)), j]
        double = a["double"][h]
        reach = a["reach"][ix]
        viewer_at_last = b["x"][q, k - j, u]
    meta = d.iloc[z["r"][s[q]]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s[q]] - z["start"][s[q]] + off) / 64
    fog = clouds(meta)
    motion = np.concatenate([rotate(POINTS[None], yaw[:, None]), speed[:, None]], axis=1)
    target = np.repeat(origin[:, None], 26, axis=1)
    target[:, :, :2] += motion * ((j + 1) / 8)[:, None, None]
    drift = obs.copy()
    drift[:, :3] += obs[:, :3] - prev[:, :3]
    drift[:, 3] += wrap(obs[:, 3] - prev[:, 3]).clip(-25, 25)
    drift[:, 4] += (obs[:, 4] - prev[:, 4]).clip(-10, 10)
    masks = {}
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="f").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for mode, eye in (("moving", drift), ("fixed", obs)):
            r = np.repeat(ids, 26)
            line = cast(scene, fog, r, eye[r], target[ids].reshape(-1, 15)).reshape(-1, 26)
            watch = degrees(np.concatenate([eye[ids, None], target[ids]], 1))[:, 0, 1:] <= 45
            masks.setdefault(mode, np.zeros(target.shape[:2], bool))[ids] = line & watch & (eye[ids, 14, None] <= 0)
        del mesh, scene, tri
    delta = origin[:, :3] - obs[:, :3]
    angle = wrap(np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0])) - obs[:, 3])
    turn = wrap(obs[:, 3] - prev[:, 3])
    gap = np.linalg.norm(delta, axis=1)
    state = np.c_[
        j,
        gap,
        angle,
        turn,
        abs(angle),
        abs(turn),
        angle * turn,
        np.linalg.norm(obs[:, :3] - prev[:, :3], axis=1),
        np.linalg.norm(obs[:, :3] - viewer_at_last[:, :3], axis=1),
        obs[:, 5:8],
        obs[:, 8].clip(0, 30),
        obs[:, 9:12],
        obs[:, 14] > 0,
        double,
    ]
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T

    def first(p, w, mask):
        ok = (src >= 0) & (dst >= 0) & (gun == 1) & mask
        keys = np.sort((100 * r[ok].astype(np.int64) + src[ok] * 10 + dst[ok]) * 10**7 + t[ok])
        ref = (100 * z["r"][s[q]].astype(np.int64) + p * 10 + w) * 10**7 + z["t"][s[q]] + off
        return np.r_[keys, 10**18][np.searchsorted(keys, ref, "right")] - ref

    hurt = (kind == 0) & (hp > 0)
    hit = first(u, v, hurt)
    back = first(v, u, hurt)
    kill = first(u, v, kind == 1)
    death = first(v, u, kind == 1)
    y = np.c_[truth, gone, hit <= 32, back <= 32, kill <= 32, death <= 32, (hit <= 32) & (hit < back)]
    print(len(q), y.sum(0), flush=True)
    np.savez(
        FILE,
        s=s,
        q=q,
        u=u,
        v=v,
        h=h,
        j=j,
        state=state,
        y=y.astype("f"),
        reach=reach,
        count=count,
        last=last,
        speed=speed,
        double=double,
        **masks,
    )


if __name__ == "__main__":
    main()
