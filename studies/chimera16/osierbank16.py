"""Osier. Spectator pressure tracks before a regular pause.

Match the same 50 ordered opposing pairs at ticks -32, -16, -8 and
zero. Static rays to head and torso, active smoke centers, alignment,
potential visibility within 50 degrees and flash reports. Use the
most recent at-or-before half-second flash sample without anticipating
new reports. Earlier stance uses the earlier inventory snapshot.
Line, smoke and flash are approximate. Keep both slots alive as of
the pause. Inputs stop at the pause. Later events enter targets only.
Development data.
"""

from pathlib import Path

import numpy as np
from competition16 import degrees
from estuarygrid16 import read
from history16 import OUT, development
from irokobank16 import BANK, K, V
from merantibank16 import FILE as MERANTI
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

FILE = OUT / "osierbank-local.npz"
LAGS = (-32, -16, -8, 0)


def tracks(d, z):
    frame = d.iloc[z["row"]].reset_index(drop=True)
    x = z["x"][:, [1, 3, 4, 5]]
    live = z["live"]
    valid = live[:, K] & live[:, V]
    head = x[..., :3].copy()
    body = head.copy()
    head[..., 2] += 64 - 18 * x[..., 11]
    body[..., 2] += 45 - 14 * x[..., 11]
    banks = [clouds(frame.assign(seconds=frame.seconds + dt / 64)) for dt in LAGS]
    wall = np.zeros((len(x), 4, 50), bool)
    smoke = np.zeros_like(wall)
    for name, ids in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        ii, j = np.where(valid[ids])
        i = ids[ii]
        for u, bank in enumerate(banks):
            src = head[i, u, K[j]]
            dst = body[i, u, V[j]]
            good = clear(scene, src, dst) | clear(scene, src, head[i, u, V[j]])
            wall[i, u, j] = good
            smoke[i[good], u, j[good]] = obscured(bank, i[good], src[good], dst[good])
        del scene, mesh, tri
    with np.load(OUT / "pastview-local.npz") as f:
        blind = f["flash"][z["row"]][:, [-2, -2, -2, -1]][:, :, K] > 0
    dist = np.linalg.norm(body[:, :, V] - head[:, :, K], axis=3)
    angle = np.stack([degrees(x[:, i])[:, K, V] for i in range(4)], 1)
    exposed = wall & ~smoke & ~blind & (angle <= 50)
    aim = np.exp(-angle / 16)
    summary = np.stack([aim, wall, smoke, blind, exposed, aim * exposed, np.exp(-dist / 900), aim * wall], 3)
    return (summary.transpose(0, 2, 1, 3) * valid[:, :, None, None]).astype("f")


def outcomes(t):
    ev = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(ev[:, 0], [t["g"], t["g"] + 1])
    hit = np.full((len(lo), 10, 2), 999)
    for b, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, gun, kind, amount = ev[l:h].T
        dt = tick - t["clock"][b]
        good = (
            (dt > 0) & (dt <= 192) & (kind == 0) & (amount > 0) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        )
        np.minimum.at(hit[b, :, 0], i[good], dt[good])
        np.minimum.at(hit[b, :, 1], j[good], dt[good])
    np.testing.assert_array_equal(hit.min((1, 2)), t["first_hit"])
    np.testing.assert_array_equal(hit < 999, t["targets"][:, :, [1, 2]] > 0)
    return hit


def main():
    d = development()[0]
    z = read()
    with np.load(BANK) as f:
        t = {k: f[k] for k in ("r", "clock", "live", "g", "first_hit", "targets")}
    np.testing.assert_array_equal(t["r"], z["row"])
    np.testing.assert_array_equal(t["clock"], z["tick"])
    np.testing.assert_array_equal(t["live"], z["live"])
    x = tracks(d, z)
    assert np.isfinite(x).all()
    print("potential sights", x[..., 4].sum((0, 1)), flush=True)
    hit = outcomes(t)
    with np.load(MERANTI) as f:
        np.testing.assert_array_equal(t["r"], f["r"])
        lag = f["lag"]
    late = (lag > 64) & (lag <= 320)
    first = hit.min(2)
    incoming = hit[..., 1] < hit[..., 0]
    label = np.where(first == 999, 0, 1 + incoming + 2 * (first > 64))
    assert not ((label > 0) & ~t["live"]).any()
    np.savez(FILE, r=t["r"], track=x, hit=hit, late=late, label=label)
    print("delayed deaths, hit classes", late.sum(), np.bincount(label[t["live"]]))


if __name__ == "__main__":
    main()
