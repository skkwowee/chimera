"""Separate shooter and victim displacement after a fresh firearm hit.

For each sampled pose compare four static rays against moving just the
victim or just the shooter from the last pre-hit pose. This measures
geometric sufficiency, without assuming either knew the other's path.
A fourth probe extends the victim's pre-hit displacement at frozen
velocity, rejecting blocked displacements at the waist. The proxy is
not a physics simulation. Aim, flash and smoke do not close a static
ray. Mask all poses after death or round end.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from refugegrid16 import read
from sight16 import TriangleMesh, clear, rtcore_scene


def lines():
    with np.load(OUT / "refugeline-local.npz") as f:
        return dict(f)


def eye(x):
    p = x[..., :3].copy()
    p[..., 2] += 64 - 18 * x[..., 11]
    return p


def rays(scene, a, b):
    start = eye(a)
    head = eye(b)
    end = b[:, :3].copy()
    end[:, 2] += 45 - 14 * b[:, 11]
    diff = end - start
    lateral = np.c_[-diff[:, 1], diff[:, 0], np.zeros(len(b), dtype="f")]
    lateral *= 12 / np.linalg.norm(lateral, axis=1, keepdims=True).clip(min=1)
    return sum(clear(scene, start, p).astype("i1") for p in [head, end, end + lateral, end - lateral])


def actors(z):
    u = np.arange(len(z["r"]))
    return [z["x"][u, :, z[k]] for k in ["i", "j"]]


def cast(d, z):
    a, b = actors(z)
    valid = (a[:, :, 5] > 0) & (b[:, :, 5] > 0)
    old = int(np.where(z["off"] == -1)[0][0])
    prior = int(np.where(z["off"] == -16)[0][0])
    shape = valid.shape
    out = {k: np.zeros(shape, dtype="i1") for k in ["forward", "back", "body", "gun", "coast", "free"]}
    for name, ix in d.iloc[z["r"]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        local, k = np.where(valid[ix])
        i = ix[local]
        s = a[i, k]
        v = b[i, k]
        st = a[i, old]
        vt = b[i, old]
        out["forward"][i, k] = rays(scene, s, v)
        out["back"][i, k] = rays(scene, v, s)
        keep = (st[:, 5] > 0) & (vt[:, 5] > 0)
        out["body"][i, k] = rays(scene, st, v) * keep
        out["gun"][i, k] = rays(scene, s, vt) * keep
        delta = vt[:, :2] - b[i, prior, :2]
        speed = delta / np.linalg.norm(delta, axis=1, keepdims=True).clip(min=60)
        dist = (z["off"][k] + 1).clip(0, 64) * (60 / 15)
        coast = vt.copy()
        coast[:, :2] += speed * dist[:, None]
        origin = vt[:, :3].copy()
        origin[:, 2] += 32
        endpoint = coast[:, :3].copy()
        endpoint[:, 2] += 32
        free = clear(scene, origin, endpoint) & keep & (b[i, prior, 5] > 0)
        out["coast"][i, k] = rays(scene, st, coast) * free
        out["free"][i, k] = free
        del mesh, scene, tri
        print(name, len(ix), flush=True)
    for k in ["body", "gun"]:
        np.testing.assert_array_equal(out["forward"][:, old], out[k][:, old])
    return dict(**out, valid=valid, off=z["off"], r=z["r"], tick=z["tick"])


def owner(f, k):
    before = np.flatnonzero(f["off"] == -1)[0]
    use = f["valid"][:, before] & f["valid"][:, k] & (f["forward"][:, before] > 0)
    body = f["body"][:, k] == 0
    gun = f["gun"][:, k] == 0
    return np.select([~use, f["forward"][:, k] > 0, body & gun, body, gun], [-1, 0, 1, 2, 3], default=4)


def main():
    d = development()[0]
    z = read()
    out = cast(d, z)
    np.savez(OUT / "refugeline-local.npz", **out)
    rows = []
    for k, dt in enumerate(out["off"]):
        if dt <= 0:
            continue
        state = owner(out, k)
        for j, name in enumerate(["clear", "either", "victim", "shooter", "joint"]):
            m = state == j
            free = m & (out["free"][:, k] > 0)
            rows.append(
                dict(
                    dt=dt,
                    owner=name,
                    n=m.sum(),
                    pairs=(state >= 0).sum(),
                    share=m.sum() / (state >= 0).sum(),
                    free=free.sum(),
                    coast=(free & (out["coast"][:, k] == 0)).sum(),
                    reappear=(m & out["valid"][:, k + 1 :].any(1) & (out["forward"][:, k + 1 :] > 0).any(1)).sum(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "refugeline.csv", index=False)
    print(df.query("dt in [16,32,64]").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
