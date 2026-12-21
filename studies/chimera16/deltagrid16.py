"""Ten-player reactions and outcomes at the injury tick. Development only.

Use inlethelp's preplant landmarks. Keep all ten identities, including
the already dead. Only living players are at risk. Measure every cause
of death, opposing firearm kills and two-second trades. Trade means a
gun kill on someone who just shot a teammate dead, with strictly later
tick and only one credit per returning kill. Keep round endings and
overlapping episodes. No later condition changes the risk set.

Estimate line changes from a quarter and half second of straight-line
motion or its reverse, blocking displacements through static geometry.
Use the present smoke bank, stance and flash proxies. No direct knowledge
of awareness or player intent. Steps and shots are emitter messages.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from focalcover16 import cast
from history16 import OUT, development
from inlethelp16 import sample
from reefhelp16 import flash
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

FILE = OUT / "deltagrid-local.npz"
OPP = np.arange(10)[:, None] // 5 != np.arange(10) // 5


def read():
    with np.load(FILE) as f:
        return dict(f)


def motion(d, z):
    cur = z["x"][:, -1]
    v = cur[:, :, :3] - z["x"][:, -2, :, :3]
    live = z["live"]
    active = OPP & live[:, :, None] & live[:, None, :]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    frame["seconds"] = (z["tick"] - z["start"]) / 64
    bank = clouds(frame)
    blind = flash(z)
    out = np.zeros((len(cur), 4, 10, 10), "f")

    def eye(p):
        loc = p[:, :3].copy()
        loc[:, 2] += 64 - 18 * p[:, 11]
        return loc

    for name, idx in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        a, b = np.where(live[idx])
        h, i, j = np.where(active[idx])
        r = idx[h]
        for t, scale in enumerate([2, 4, -2, -4]):
            pose = cur[idx].copy()
            start = eye(pose[a, b])
            change = v[idx[a], b] * scale
            move = np.linalg.norm(change, axis=-1) > 0
            move[move] = clear(scene, start[move], (start + change)[move])
            pose[a, b, :3] += move[:, None] * change
            p = pose[h, i]
            q = pose[h, j]
            body = q[:, :3].copy()
            body[:, 2] += 45 - 14 * q[:, 11]
            out[r, t, i, j] = cast(scene, p, q).mean(1) * ~obscured(bank, r, eye(p), body) * ~blind[r, i]
        del mesh, scene, tri
    return out


def events(z):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    n = len(z["r"])
    emit = np.zeros((n, 2, 10, 2), np.int16)
    damage = np.zeros((n, 2, 10, 10), np.int16)
    died = np.full((n, 10), 999, np.int16)
    killer = np.full_like(died, -1)
    trade = np.zeros_like(died, bool)
    for k, (r, t) in enumerate(zip(z["r"], z["tick"], strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, clock, i, j, gun, kind, dmg = log[lo:hi].T
        lag = clock - t
        old = (lag > -64) & (lag <= 0) & (i >= 0)
        recent = (lag > -32).astype(int)
        use = old & (((kind == 2) & (gun == 1)) | (kind == 3))
        np.add.at(emit[k], (recent[use], i[use], kind[use] - 2), 1)
        opp = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1)
        use = old & opp & (kind == 0) & (dmg > 0)
        np.add.at(damage[k], (recent[use], i[use], j[use]), dmg[use])
        death = (j >= 0) & (kind == 1)
        use = death & (lag > 0) & (lag <= 320)
        assert z["live"][k, j[use]].all()
        assert (lag[use] <= z["remaining"][k]).all()
        died[k, j[use]] = lag[use]
        for h in np.flatnonzero(use & opp):
            killer[k, j[h]] = i[h]
            prior = death & opp & (i == j[h]) & (lag < lag[h]) & (lag >= lag[h] - 128)
            trade[k, j[h]] = prior.any()
    return dict(emit=emit, damage=damage, died=died, killer=killer, trade=trade)


def main():
    d = development()[0]
    z = sample(d)
    with np.load(OUT / "inlethelp-local.npz") as f:
        for key in ("r", "tick", "i", "j", "guard"):
            np.testing.assert_array_equal(f[key], z[key])
        z["chosen"] = f["chosen"]
    z.update(events(z))
    z["line"] = motion(d, z)
    rows = []
    live = z["live"]
    for horizon in [32, 64, 128, 192, 320]:
        loss = z["died"] <= horizon
        rows.append(
            dict(
                ticks=horizon,
                injuries=len(live),
                rounds=len(np.unique(z["r"])),
                at_risk=live.sum(),
                deaths=loss.sum(),
                gun_kills=(loss & (z["killer"] >= 0)).sum(),
                trade_kills=(loss & z["trade"]).sum(),
                both_losses=loss.reshape(-1, 2, 5).any(2).all(1).sum(),
                ended=(z["remaining"] <= horizon).sum(),
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "deltagrid.csv", index=False)
    np.savez(FILE, **z)


if __name__ == "__main__":
    main()
