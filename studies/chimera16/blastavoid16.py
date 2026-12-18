"""Descriptive HE movement after launch. Actual perception of HE is unknown.

Use the prefix bounce prediction and past 8 Hz poses, never future landing.
Compare across independent series using one-to-one greedy matching.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def observations():
    scored, extra = [pd.read_csv(OUT.parent / "chimera12" / k / "rows.csv") for k in ("", "extra")]
    series = pd.concat([scored, extra]).series.to_numpy()
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    flight = np.load(OUT / "flight-local.npy")
    pred = np.load(OUT / "flightpath-local.npz")
    lag = np.load(OUT / "hurttype-local.npy", mmap_mode="r")
    age = flight[..., 0].astype(int) - 1
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    r, i, j = np.where((age >= 16)[:, :, None] & rival & (pose[:, -1, None, :, 5] > 0))
    center = pred["position"][r, i, 2]
    clear = pred["clear"][r, i, j]
    pos = pose[r, :, j, :3]
    pos[..., 2] += 36
    dist = np.linalg.norm(pos - center[:, None], axis=2)
    pre = 16 - (age[r, i] + 7) // 8
    k = np.arange(len(r))
    old = 4 * (dist[k, pre] - dist[k, pre - 2])
    new = 4 * (dist[:, -1] - dist[:, -3])
    fuse = 104 - age[r, i]
    hit = lag[r, i, j, 1]
    ok = (dist[:, -1] < 500) & (pose[r, pre - 2, j, 5] > 0)
    ok &= (np.abs(new) < 400) & (np.abs(old) < 400)
    d = pd.DataFrame(
        dict(
            series=series[r],
            scored=r < len(scored),
            clear=clear,
            dist=dist[:, -1],
            fuse=fuse,
            before=old,
            radial=new,
            speed=4 * np.linalg.norm(pos[:, -1] - pos[:, -3], axis=1),
            near=np.linalg.norm(pos[:, -1] - flight[r, i, 1:4], axis=1) < 400,
            hit=(hit > 0) & (abs(hit - fuse) <= 1),
        )
    )
    return d[ok]


def compare(g, strict):
    a = g[g.radial > 40].reset_index(drop=True)
    b = g[g.radial < -40].reset_index(drop=True)

    def delta(key):
        return abs(a[key].to_numpy()[:, None] - b[key].to_numpy())

    dist, fuse, speed = delta("dist"), delta("fuse"), delta("speed")
    use = (dist <= 45) & (fuse <= 8) & (speed <= 80)
    use &= a.clear.to_numpy()[:, None] == b.clear.to_numpy()
    use &= delta("series") > 0
    score = dist / 45 + fuse / 8 + speed / 80
    if strict:
        use &= delta("before") <= 60
        score += delta("before") / 60
    ii, jj = np.where(use)
    left, right = [], []
    for ix in np.argsort(score[ii, jj]):
        i, j = ii[ix], jj[ix]
        if i not in left and j not in right:
            left.append(i)
            right.append(j)
    x, y = a.iloc[left], b.iloc[right]
    vals = dict(
        eligible=len(g),
        away=len(a),
        toward=len(b),
        pairs=len(x),
        series=len(set(x.series) | set(y.series)),
        before=g.before.mean(),
        radial=g.radial.mean(),
        away_only=(x.hit.to_numpy() & ~y.hit.to_numpy()).sum(),
        toward_only=(~x.hit.to_numpy() & y.hit.to_numpy()).sum(),
    )
    for name, sub in [("away", x), ("toward", y)]:
        for col in ["dist", "fuse", "before", "radial", "speed", "hit"]:
            vals[name + "_" + col] = sub[col].mean()
    return vals


def main():
    d = observations()
    rows = []
    for name, group in [
        ("all", d),
        ("scored", d[d.scored]),
        ("extra", d[~d.scored]),
        ("late", d[d.fuse <= 32]),
        ("earlier", d[d.fuse > 32]),
        ("near_projectile", d[d.near]),
        ("clear", d[d.clear]),
    ]:
        for strict in (False, True):
            rows.append(dict(group=name, match_pretrend=strict, **compare(group, strict)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "blastavoid.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
