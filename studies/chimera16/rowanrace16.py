"""First collection of an unresolved C4, development only.

Give every living T a candidate score using only through-pause poses.
Clock and resources, current route, heading relative to the release,
and time to pass closest under constant velocity enter in stages.
Motion uses a one-second difference. The projection uses the last
half-second. Origin is the last release marker, never a future pickup.
Scale to unit total if independently estimated marginals exceed one.
Train separate models for pickup and for possession after five seconds.
No subsequent event selects which loose clocks enter either fit.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from oaknet16 import SPLITS, read
from rowangrid16 import FILE
from sklearn.linear_model import LogisticRegression


def features(d, h, z, g, ix):
    r = z["r"][ix]
    live = z["live"][ix]
    n = len(r)
    peer = rotate(live)
    row = np.arange(n)[:, None]
    x = h[r, -1]
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7] / 5000
    clock = d.seconds.to_numpy()[r, None] / 100
    t, ct = live[:, :5].sum(1, keepdims=True), live[:, 5:].sum(1, keepdims=True)
    table = pd.read_pickle(OUT / "groundclock-local.pkl")
    with np.load(OUT / "leanbomb-freeze-local.npz") as f:
        early = pd.DataFrame(dict(f))
    tab = pd.concat([table, early]).sort_values("row")
    np.testing.assert_array_equal(tab.row, r)
    dest = tab[["x", "y", "z"]].to_numpy()[:, None]
    gap = g["gap"][ix]
    block = g["main"][ix]
    near = block[:, :, 0]
    view = block[:, :, 6]
    close = near * live

    def pack(*cols):
        return np.stack(np.broadcast_arrays(*cols), 2)

    rest = np.where(~np.eye(5, dtype=bool), close[:, None, :5], 0).max(2)
    pressure = close[:, 5:].max(1, keepdims=True)
    static = pack(
        near,
        near**2,
        near**4,
        np.log1p(gap / 250),
        block[:, :, 2],
        view,
        view * near,
        hp,
        gear,
        clock,
        clock**2,
        t / 5,
        ct / 5,
        pressure,
        near * pressure,
        block[:, :, 18],
        block[:, :, 19],
        block[:, :, 20],
    )
    base = np.concatenate([static[:, :5], pack(rest, rest * near[:, :5])], 2)

    def projection(k):
        pose = h[r, k, :, :3]
        v = 2 * (pose - h[r, k - 1, :, :3])
        dist = dest - pose
        dot = (v * dist).sum(2)
        time = (dot / (v * v).sum(2).clip(min=100)).clip(0, 2)
        projected = np.linalg.norm(dist - time[:, :, None] * v, axis=2)
        approach = np.exp(-projected / 350)
        speed = np.linalg.norm(v, axis=2).clip(max=300) / 250
        yaw = np.deg2rad(h[r, k, :, 3])
        angle = np.arctan2(dist[:, :, 1], dist[:, :, 0])
        towards = np.cos(yaw - angle)
        line = np.exp(-np.linalg.norm(dist, axis=2) / 350)
        tight = np.exp(-12 * (1 - towards))
        return pack(
            approach,
            approach - line,
            approach * near,
            approach * speed,
            speed,
            speed * near,
            tight,
            tight * near,
            tight * speed,
            towards * speed,
            near * towards * speed,
            view * speed,
            view * approach,
            view * towards,
        )

    prior = projection(-3)
    move = projection(-1)

    def add(k, m):
        return np.concatenate([base, g[k][ix, :5, 8:18], m[:, :5]], 2)

    return dict(
        static=base,
        motion=np.concatenate([base, block[:, :5, 8:18]], 2),
        full=add("main", move),
        stale=add("stale", prior),
        wrong=add("wrong", move[row, peer]),
        lag=add("main", prior),
    )


def solve():
    d, h = development()[:2]
    z = read()
    with np.load(FILE) as f:
        g = dict(f)
    ix = np.flatnonzero(g["loose"])
    x = features(d, h, z, g, ix)
    r = z["r"][ix]
    live = z["live"][ix, :5]
    rows = []
    obs, i = np.where(live)
    for s in SPLITS:
        train = z[s + "_train"][:, ix]
        test = z[s + "_test"][:, ix]
        keep = test.any(0)
        bank = {}
        for task in ("first", "holder"):
            who = g[task][ix]
            mask = np.ones(len(ix), bool) if task == "first" else z["known"][ix]
            y = who[obs] == i
            for key, a in x.items():
                if task == "holder" and key not in ("full", "static"):
                    continue
                if s != "strict" and key == "lag":
                    continue
                values = a[obs, i]
                p = np.zeros_like(live, float)
                for tr, te in zip(train, test, strict=True):
                    use = tr[obs] & mask[obs]
                    dest = te[obs]
                    assert not (tr & te).any()
                    model = LogisticRegression(C=0.3, solver="newton-cholesky", tol=2e-6)
                    model.fit(values[use], y[use])
                    p[obs[dest], i[dest]] = model.predict_proba(values[dest])[:, 1]
                total = p.sum(1, keepdims=True)
                p /= np.maximum(1, total)
                assert not p[~live].any()
                bank[task + "_" + key] = np.column_stack([p, (1 - p.sum(1)).clip(min=0)])[keep]
            print(s, task, flush=True)
        rows.extend((r[keep]).tolist())
        np.savez(OUT / f"rowanrace-{s}-local.npz", r=r[keep], **bank)
    assert np.isin(r, rows).all()


if __name__ == "__main__":
    solve()
