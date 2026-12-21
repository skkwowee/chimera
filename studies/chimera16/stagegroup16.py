"""Item readiness and five-second joint approaches, with strict refits.

Benchmark probabilities come from commitstrict16. Now and lag assign
equipment to the observed player. Peer permutes living teammates
without changing side totals. A snapshot is early if fewer than two
attackers gained over 62.5 units in the preceding second.
"""

import numpy as np
import pandas as pd
from commitjoint16 import branch, data, decode, labels, summarize
from commitstrict16 import compare
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from order16 import weights
from stagekit16 import kit, still


def describe(g, z):
    def count(v):
        return v.reshape(len(z), 2, 5, -1).sum(2).reshape(len(z), -1)

    active = np.stack([z[..., 0], z[..., 1], z[..., 7], z[..., 8:].any(2)], -1)
    room = g["route"][:, 0] >= 300
    out = [count(z)]
    for cond in [room & still(g), room & (g["align"][:, 0, :, 0] > 0.7), room & (g["step"][:, 0, -1] > 0.25)]:
        out.append(count(active * cond[..., None]))
    return np.column_stack(out)


def designs(g):
    now, lag = kit(g)
    peer = now[np.arange(len(now))[:, None], g["peer"]] * g["live"][..., None]
    Z = dict(now=describe(g, now), lag=describe(g, lag), peer=describe(g, peer))
    np.testing.assert_array_equal(Z["now"][:, :22], Z["peer"][:, :22])
    return Z


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    g, t = data()
    r = t["r"]
    x, possible = summarize(g)
    y = labels(t)
    z = designs(g)
    full = {k: np.c_[x["full"], v].astype(float) for k, v in z.items()}
    pred = {k: np.zeros((len(r), 4)) for k in z}
    for num, (a, b) in enumerate(partners(d, r, n, "both", True)):
        for k, v in full.items():
            pred[k][b] = branch(v, y, a, b, possible)[0]
        if num % 15 == 0:
            print(num, flush=True)
    for v in pred.values():
        np.testing.assert_allclose(v.sum(1), 1)
    with np.load(OUT / "commitstrict-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        pred["base"] = f["full"]
    np.savez(OUT / "stagegroup-local.npz", r=r, **pred)
    truth = np.eye(4)[y @ np.array([1, 2])]
    mover = (g["step"][:, 0, -1] > 0.25) & g["live"]
    masks = dict(
        all=r >= 0,
        early=mover[:, :5].sum(1) < 2,
        quiet=~mover.any(1),
        core=r < n,
        extra=r >= n,
        still=still(g)[:, :5].sum(1) >= 2,
    )
    rows = []
    for scope, mask in masks.items():
        frame = d.iloc[r[mask]]
        w = weights(frame)
        loss = {}
        for k, p in pred.items():
            err = p[mask] - truth[mask]
            loss[k] = np.c_[decode(err)[:, :2] ** 2, (err**2).sum(1)]
        for ref in ["base", "peer", "lag"]:
            for j, task in enumerate(["T", "CT", "joint"]):
                v = loss[ref][:, j] - loss["now"][:, j]
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        ref=ref,
                        n=mask.sum(),
                        brier=w @ loss["now"][:, j],
                        gain=w @ v,
                        **compare(frame, v, w),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "stagegroup.csv", index=False)


if __name__ == "__main__":
    main()
