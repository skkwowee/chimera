"""Outcome cache only. Recast head and torso after 16 or 32 ticks.
Hold the opponent and smoke fixed as an observer motion control."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitecontestscore16 import development, read, sample
from crocoiteonairray16 import OUT, ROOT, TriangleMesh, clear, clouds, eye, obscured, rtcore_scene

FILE = ROOT.parent / "crocoiteclearancefuture-lines-local.npz"


def cast(scene, fog, r, observer, target):
    src = eye(observer)
    head = eye(target)
    body = target[:, :3].copy()
    body[:, 2] += 45 - 14 * target[:, 11]
    one = clear(scene, src, head) & ~obscured(fog, r, src, head)
    two = clear(scene, src, body) & ~obscured(fog, r, src, body)
    return one | two


def main():
    z = sample()
    a = read()
    s, h = a["s"], a["h"]
    d = development()[0]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] + h - z["start"][s]) / 64
    fog = clouds(meta)
    x = z["x"][s, np.searchsorted(z["off"], h)]
    now = z["view"][s, np.searchsorted(z["hs"], h)]
    past = x[:, :, 5] > 0
    block = past[:, None, :] & past[:, :, None] & ~now & (np.arange(10)[None, :] // 5 != np.arange(10)[:, None] // 5)
    rows = []
    save = dict(s=s, h=h)
    for dt in (16, 32):
        stop = h + dt
        np.testing.assert_array_equal(z["off"][np.searchsorted(z["off"], stop)], stop)
        later = z["x"][s, np.searchsorted(z["off"], stop)]
        smoke = clouds(meta.assign(seconds=meta.seconds + dt / 64))
        active = (z["remaining"][s] >= stop) & (z["plant"][s] > z["t"][s] + stop)
        live = (later[:, :, 5] > 0) & active[:, None]
        valid = block & live[:, None, :] & live[:, :, None]
        result = np.zeros((*block.shape, 5), bool)
        for name, ids in meta.groupby("map").indices.items():
            tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            for lo in range(0, len(ids), 400):
                m = ids[lo : lo + 400]
                j, p, q = np.where(valid[m])
                if not len(j):
                    continue
                r = m[j]
                actual = cast(scene, smoke, r, later[r, p], later[r, q])
                fixed = cast(scene, fog, r, later[r, p], x[r, q])
                target = cast(scene, fog, r, x[r, p], later[r, q])
                result[r, p, q] = np.c_[actual, fixed, target, actual & (later[r, p, 14] <= 0), fixed & ~target]
            rows.append(
                dict(
                    map=name,
                    dt=dt,
                    blocked=block[ids].sum(),
                    eligible=valid[ids].sum(),
                    opened=result[ids, :, :, 0].sum(),
                    own=result[ids, :, :, 1].sum(),
                )
            )
            del mesh, scene, tri
        check = valid & (stop <= 32)[:, None, None]
        np.testing.assert_array_equal(
            result[:, :, :, 0][check], z["view"][s, np.searchsorted(z["hs"], stop.clip(max=32))][check]
        )
        save["out" + str(dt)] = result
        save["ok" + str(dt)] = valid
        print(dt, valid.sum(), result.sum((0, 1, 2)), flush=True)
    np.savez(FILE, **save)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteclearancefuture.csv", index=False)


if __name__ == "__main__":
    main()
