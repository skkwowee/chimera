"""Split the round update into current bodies, resources, geometry and aim.
All variants train and test at identical clocks and on the same rounds."""

import numpy as np
import pandas as pd
from crocoiteonairprice16 import board, design, development, g, m, predict, sample, score, units


def main():
    d = development()[0]
    z = sample()
    s, h, a, live, rays = board(z)
    x = design(d, z, s, h, a, live, rays)
    start = np.searchsorted(s, s)
    prior = x[start]
    assert x.shape[1] == 34
    rr, r = np.unique(z["r"][s], return_inverse=True)
    y = d.win.to_numpy()[z["r"][s]].astype(float)
    later = h == 32
    intact = live.all(1)
    clean = intact & (a[:, :, 5] == a[start, :, 5]).all(1)
    plan = units(
        dict(r=rr),
        r,
        dict(
            all=later, intact=later & intact, clean=later & clean, damage=later & intact & ~clean, death=later & ~intact
        ),
    )

    def update(*spans):
        v = prior.copy()
        for lo, hi in ((0, 4), *spans):
            v[:, lo:hi] = x[:, lo:hi]
        return v

    designs = dict(
        full=x,
        count=update((4, 6)),
        resources=update((4, 14)),
        noview=update((4, 14), (22, 34)),
        noaim=update((4, 14), (18, 34)),
        noroute=update((4, 22)),
        view=update((14, 22)),
        clock=update(),
    )
    # Rotate yaw/pitch only among surviving teammates and recompute
    # the four aim summaries. All positions, occlusion and counts stay true.
    q, u = np.where(live)
    _, first, idx, n = np.unique(q * 2 + u // 5, return_index=True, return_inverse=True, return_counts=True)
    peer = first[idx] + (np.arange(len(q)) - first[idx] + 1) % n[idx]
    rot = a.copy()
    rot[q, u, 3:5] = a[q, u[peer], 3:5]
    stale = a.copy()
    stale[:, :, 3:5] = a[start, :, 3:5]
    for name, pose in (("wrong", rot), ("stale", stale)):
        controls = design(d, z, s, h, pose, live, rays)
        variant = x.copy()
        variant[later, 14:18] = controls[later, 14:18]
        designs[name] = variant
    rows = []
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cv = tr[:, s], te[:, s]
        pred = {name: predict(v, y, cv) for name, v in designs.items()}
        pred["frozen"] = pred["full"][start]
        score(rows, d, plan, split, "state", {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}, ["win"], "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteonairstate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
