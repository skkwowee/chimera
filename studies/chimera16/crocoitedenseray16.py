"""Dense development labels. Grid and pre-impact audit are separate.
No off-grid pose or impact time is used for a model input."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitebreakray16 import OUT, TriangleMesh, cast, clear, clouds, development, events, eye, rtcore_scene, sample
from crocoitedenseraw16 import AUDIT, GRID, ROOT, parts
from crocoitetakeray16 import FILE as PAIR

FILE = ROOT.parent / "crocoitedenseray-labels-local.npz"


def read():
    all_x = []
    all_pre = []
    all_s = []
    all_last = []
    pos = 0
    for _, _, file, sel, ids, _, _, last, _, _ in parts():
        with np.load(file) as f:
            for k, a in dict(ids=ids, sel=sel, last=last).items():
                np.testing.assert_array_equal(f[k], a)
            np.testing.assert_array_equal(sel, pos + np.arange(len(sel)))
            pos += len(sel)
            all_x.append(f["x"])
            all_pre.append(f["exact"])
            all_s.append(ids)
            all_last.append(last)
    return (np.concatenate(all_x), np.concatenate(all_pre), np.concatenate(all_s), np.concatenate(all_last))


def angle(a, b):
    d = b[:, :3] - eye(a)
    d[:, 2] += 45 - 14 * b[:, 11]
    yaw, pitch = np.deg2rad(a[:, 3:5]).T
    f = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    return np.rad2deg(np.arccos(((f * d).sum(1) / np.linalg.norm(d, axis=1).clip(1)).clip(-1, 1)))


def main():
    z = sample()
    d = development()[0]
    with np.load(AUDIT) as f:
        s, w, p, v, give, take, end = [f[k] for k in ("s", "w", "p", "v", "give", "take", "end")]
    x, pre, ids, last = read()
    q = np.searchsorted(ids, s)
    np.testing.assert_array_equal(ids[q], s)
    hit = np.minimum(give, take)
    np.testing.assert_array_equal(last, np.where(hit < 999, hit - 1, 32))
    h = np.column_stack([np.broadcast_to(GRID, (len(s), len(GRID))), last])
    ticks = z["t"][ids, None] + GRID
    meta = d.iloc[z["r"][ids]].reset_index(drop=True)
    grid = meta.iloc[np.repeat(np.arange(len(ids)), len(GRID))].copy()
    grid["seconds"] = ((ticks - z["start"][ids, None]) / 64).ravel()
    exact = meta.iloc[q].copy()
    exact["seconds"] = (z["t"][s] + last - z["start"][s]) / 64
    smoke = clouds(pd.concat([grid, exact], ignore_index=True))
    live = x[:, :, :, 5] > 0
    clock = (100 * z["r"][s].astype(np.int64)[:, None] + np.stack([w, p, v], 1)) * 10**7 + z["t"][s, None]
    count = events(z)

    def alive(i, k):
        ok = np.c_[live[q, :, i], pre[np.arange(len(s)), i, 5] > 0]
        return ok & (count("dead", 32, h, clock[:, k, None]) == 0) & (h <= end[:, None])

    ok = alive(w, 0) & alive(p, 1)
    orig = alive(v, 2)
    ok[:, -1] &= hit < 999
    line = np.zeros(h.shape, bool)
    back = line.copy()
    wall = line.copy()
    angles = np.full((*h.shape, 2), 180, "f")
    flash = np.zeros((*h.shape, 2), bool)
    for name, ix in meta.iloc[q].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, k = np.where(ok[ix])
        r = ix[a]
        for j in range(0, len(r), 24000):
            b = r[j : j + 24000]
            c = k[j : j + 24000]
            extra = c == len(GRID)
            box = q[b] * len(GRID) + c
            box[extra] = len(grid) + b[extra]

            def pose(i, b=b, c=c, extra=extra):
                val = x[q[b], c.clip(max=len(GRID) - 1), i[b]]
                val[extra] = pre[b[extra], i[b[extra]]]
                return val

            src, dst = pose(w), pose(p)
            line[b, c] = cast(scene, smoke, box, src, dst)
            back[b, c] = cast(scene, smoke, box, dst, src)
            body = dst[:, :3].copy()
            body[:, 2] += 45 - 14 * dst[:, 11]
            wall[b, c] = clear(scene, eye(src), eye(dst)) | clear(scene, eye(src), body)
            angles[b, c] = np.c_[angle(src, dst), angle(dst, src)]
            flash[b, c] = np.c_[src[:, 14] > 0, dst[:, 14] > 0]
        del mesh, scene, tri
        print(name, len(ix), flush=True)
    assert not line[:, 0].any()
    with np.load(PAIR) as f:
        keep = ~z["view"][f["s"][f["q"]], 7, f["w"], f["p"][f["q"]]]
        np.testing.assert_array_equal(line[:, [4, 8]], f["future"][keep, :, 2])
    np.savez(
        FILE, s=s, w=w, p=p, v=v, h=h, ok=ok, orig=orig, line=line, back=back, wall=wall, angles=angles, flash=flash
    )
    rows = []
    for scope, mask in dict(all=s >= 0, first=give < take, second=take < give, none=hit == 999).items():
        for k, t in enumerate([*GRID, -1]):
            valid = mask & ok[:, k]
            rows.append(
                dict(
                    scope=scope,
                    tick=t,
                    n=mask.sum(),
                    valid=valid.sum(),
                    line=line[valid, k].sum(),
                    reverse=back[valid, k].sum(),
                    wall=wall[valid, k].sum(),
                    prior=(line[valid, k] & (h[valid, k] < hit[valid])).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitedenseray.csv", index=False)


if __name__ == "__main__":
    main()
