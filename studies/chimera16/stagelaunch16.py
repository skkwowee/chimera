"""Is a newly drawn knife a tell for running, or for the destination?

Model any 300-unit surviving displacement before choosing a route.
At scoring, integrate both possible outcomes of that movement. Keep
the conditional destination diagnostic separate. Future movement
never selects a feature at prediction. Use stagekit's strict folds.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from commitwave16 import binary, data, player
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from stagekit16 import kit


def study(d, h, g, t, n, side):
    with np.load(OUT / f"stagekit-{side}-local.npz") as f:
        i, j, y = f["i"], f["j"], f["y"]
        direct = f["own"]
    r = t["r"]
    k = r[i]
    after = t["after"][i]
    live = t["survives"][i, j]
    dist = np.linalg.norm(h[np.maximum(after, 0), -1, j, :3] - h[k, -1, j, :3], axis=1)
    moved = live & (dist >= 300)
    assert not (y.astype(bool) & ~moved).any()
    u, v, _, forms = player(g, side)
    ids = np.searchsorted(u * 10 + v, i * 10 + j)
    np.testing.assert_array_equal(u[ids] * 10 + v[ids], i * 10 + j)
    base = forms["full"][ids].astype(float)
    now, _ = kit(g)
    own = now[i, j]
    team = now.reshape(len(r), 2, 5, -1).sum(2)[i, side]
    x = dict(base=base, own=np.c_[base, team, own])
    pred = {k: np.zeros((len(i), 2)) for k in x}
    for ii, (a, b) in enumerate(partners(d, r, n, "both", True)):
        tr, te = a[i], b[i]
        if not te.any():
            continue
        for name, z in x.items():
            pred[name][te, 0] = binary(z[tr], moved[tr], z[te])
            at = tr & moved
            pred[name][te, 1] = binary(z[at], y[at], z[te])
        if ii % 30 == 0:
            print(side, ii, flush=True)
    p, q = pred["own"].T
    u, v = pred["base"].T
    assert np.all(p > 0) and np.all(q > 0)
    np.savez(OUT / f"stagelaunch-{side}-local.npz", i=i, j=j, run=p, aim=q, base_run=u, base_aim=v, moved=moved)
    rows = []
    for scope, mask in dict(
        all=k >= 0, core=k < n, extra=k >= n, drew=own[:, 5], held=own[:, 0] & ~own[:, 5], lost=own[:, 8:].any(1)
    ).items():
        for task, lhs, rhs, truth, test in [
            ("run", p, u, moved, mask),
            ("given_run", q, v, y, mask & moved),
            ("vs_direct", p * q, direct, y, mask),
            ("run_only", p * v, u * v, y, mask),
            ("route_only", u * q, u * v, y, mask),
            ("both", p * q, u * v, y, mask),
        ]:
            f = d.iloc[k[test]]
            w = np.ones(test.sum()) / test.sum()
            loss = (lhs[test] - truth[test]) ** 2
            gain = (rhs[test] - truth[test]) ** 2 - loss
            rows.append(
                dict(
                    side=["T", "CT"][side],
                    scope=scope,
                    task=task,
                    n=test.sum(),
                    hits=truth[test].sum(),
                    rate=truth[test].mean(),
                    forecast=lhs[test].mean(),
                    reference=rhs[test].mean(),
                    brier=loss.mean(),
                    gain=gain.mean(),
                    **compare(f, gain, w),
                )
            )
    return rows


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    g, t = data()
    rows = [x for s in (0, 1) for x in study(d, h, g, t, n, s)]
    pd.DataFrame(rows).to_csv(OUT / "stagelaunch.csv", index=False)


if __name__ == "__main__":
    main()
