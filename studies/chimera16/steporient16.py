"""Retrospective listener yaw around exact opposing step onsets after plant."""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from sight16 import TriangleMesh, clear, rtcore_scene


def wrap(v):
    return (v + 180) % 360 - 180


def blocked(scene, a, b):
    eye = a[:, 2:5].copy()
    eye[:, 2] += 64 - 18 * a[:, 7]
    body = b[:, 2:5].copy()
    body[:, 2] += 45 - 14 * b[:, 7]
    head = b[:, 2:5].copy()
    head[:, 2] += 64 - 18 * b[:, 7]
    v = body - eye
    off = np.c_[-v[:, 1], v[:, 0], np.zeros(len(v))]
    off *= 12 / np.linalg.norm(off, axis=1, keepdims=True).clip(min=1)
    return ~np.logical_or.reduce([clear(scene, eye, z) for z in (body, head, body + off, body - off)])


def links(scene, x, e, radius):
    step = e[:, :, 6]
    np.testing.assert_array_equal(step, radius >= 0)
    if len(x) <= 97:
        return

    def prefix(v):
        return np.pad(v.cumsum(0), ((1, 0), (0, 0)))

    count = prefix(step)
    shots = prefix(e[:, :, 4])
    grid = np.arange(64, len(x) - 32)
    quiet = count[grid] == count[grid - 32]
    placebo = (grid[:, None] % 16 == 0) & (count[grid + 33] == count[grid])
    g, b = np.where(quiet & (step[grid] | placebo))
    t = grid[g]
    r, a = np.where((x[t + 32, :, 0] > 0) & (x[t + 32, b, 0, None] > 0) & (np.arange(10) // 5 != b[:, None] // 5))
    t, b = t[r], b[r]
    gap = prefix(x[:, :, 0] <= 0)
    good = (gap[t + 33, a] == gap[t - 64, a]) & (gap[t + 33, b] == gap[t - 64, b])
    t, a, b = t[good], a[good], b[good]
    delta = x[t - 1, b, 2:5] - x[t, a, 2:5]
    dist = np.linalg.norm(delta, axis=1)
    yaw = x[t, a, 5]
    bearing = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    err = wrap(bearing - yaw)
    use = (dist <= 1800) & (abs(err) >= 15) & (abs(err) <= 150)
    if not use.any():
        return
    t, a, b, dist, err, bearing = [v[use] for v in (t, a, b, dist, err, bearing)]
    mask = np.stack([blocked(scene, x[t + j, a], x[t + j, b]) for j in (-32, -16, 0, 8, 16, 24, 32)], 1)
    src = step[t, b]
    assert (radius[t[src], b[src]] == 1100).all()
    nofire = (shots[t + 33] - shots[t - 32]).sum(1) == 0

    def turn(u, v):
        return np.sign(err) * wrap(x[t + v, a, 5] - x[t + u, a, 5])

    def speed(slot):
        return 8 * np.linalg.norm(x[t, slot, 2:4] - x[t - 8, slot, 2:4], axis=1)

    return pd.DataFrame(
        dict(
            step=src,
            ct=a >= 5,
            distance=dist,
            angle=abs(err),
            height=abs(x[t, b, 4] - x[t, a, 4]),
            source=speed(b),
            listener=speed(a),
            pre=turn(-32, 0),
            previous=turn(-64, -32),
            early=turn(0, 8),
            middle=turn(8, 16),
            late=turn(16, 32),
            post=turn(0, 32),
            gain=abs(err) - abs(wrap(bearing - x[t + 32, a, 5])),
            hidden=mask[:, :3].all(1),
            stays=mask.all(1),
            nofire=nofire,
            quiet=count[t, b] == count[t - 64, b],
        )
    )


def main():
    dev = load_forecasts()[0]
    rows = []
    for name, group in dev.groupby("map"):
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for (series, demo), _ in group.groupby(["series", "demo"]):
            key = f"{series}_{demo}.npz"
            with np.load(OUT / "tapclock_v2_local" / key) as data, np.load(OUT / "stepradius_local" / key) as rad:
                for k, _, _ in data["spans"]:
                    z = links(scene, data[f"x{k}"], data[f"e{k}"], rad[str(k)])
                    if z is not None:
                        rows.append(z.assign(series=series, demo=demo, round=k))
        del mesh, scene, tri
    df = pd.concat(rows, ignore_index=True)
    df.to_pickle(OUT / "steporient-local.pkl")
    summarize(df)


def summarize(df):
    rows = []
    for scope, flag in [
        ("prior", df.hidden),
        ("blocked", df.stays),
        ("quiet", df.stays & df.nofire),
        ("long", df.stays & df.nofire & df.quiet),
        ("open", ~df.hidden),
    ]:
        for region, band in [("inside", df.distance <= 1100), ("outside", df.distance > 1100)]:
            for who, side in [("all", df.ct | ~df.ct), ("CT", df.ct), ("T", ~df.ct)]:
                z = df[flag & band & side & df.step]
                if z.empty:
                    continue
                rows.append(
                    dict(
                        scope=scope,
                        region=region,
                        listener=who,
                        links=len(z),
                        rounds=z.groupby(["series", "demo", "round"]).ngroups,
                        series=z.series.nunique(),
                        positive=(z.groupby("series").post.mean() > 0).sum(),
                        toward=(z.post >= 5).sum(),
                        away=(z.post <= -5).sum(),
                        **z[["previous", "pre", "early", "middle", "late", "post", "gain"]].mean().to_dict(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "steporient.csv", index=False)


if __name__ == "__main__":
    main()
