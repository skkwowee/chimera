"""Test time assignments conditional on both the first-pair and time marginals."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, weights
from pathtrade16 import C, I, J, truth
from timedtrade16 import bins


def paired(full):
    flat = full.reshape(-1, 5, 5, 3)
    p = np.broadcast_to(flat.sum(3, keepdims=True) / 3, flat.shape).copy()
    active = np.arange(len(flat))
    targets = [flat.sum(i, keepdims=True) for i in (1, 2, 3)]
    for step in range(5000):
        x = p[active]
        for i, goal in enumerate(targets, 1):
            x *= goal[active] / x.sum(i, keepdims=True).clip(min=1e-30)
        p[active] = x
        if step % 5 == 0:
            err = np.maximum.reduce(
                [
                    abs(x.sum(i, keepdims=True) - goal[active]).reshape(len(x), -1).max(1)
                    for i, goal in enumerate(targets, 1)
                ]
            )
            active = active[err > 1e-10]
            if not len(active):
                break
    for i in (1, 2, 3):
        np.testing.assert_allclose(p.sum(i), flat.sum(i), atol=1e-9, rtol=0)
    return p.reshape(full.shape)


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    live = development()[1][:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    r, e, _ = truth(valid, valid[..., None] & live[:, C])
    r, e = r[r < n], e[r < n]
    y = np.zeros((n, 2, 5, 5, 3))
    y.reshape(n, 50, 3)[r, e, bins(r, e)] = 1
    rows = []
    for split in ("maps", "teams"):
        cache = np.load(OUT / f"timedtrade-{split}-local.npz")
        q = np.load(OUT / f"fallcredit-{split}-local.npz")["joint"][..., None]
        full = q * cache["clock"].reshape(y.shape)
        for control, axis in [("prior", None), ("side", (2, 3)), ("killer", (3,)), ("victim", (2,)), ("paired", ())]:
            if control == "paired":
                p = paired(full)
            elif axis is None:
                p = q * cache["prior"][:, None, None, None, :]
            else:
                p = q * full.sum(axis, keepdims=True) / q.sum(axis, keepdims=True).clip(min=1e-30)
                np.testing.assert_allclose(p.sum(axis), full.sum(axis), atol=1e-12)
            np.testing.assert_allclose(p.sum(4), q[..., 0], atol=1e-12)
            for task, axes in [("pair", ()), ("time", (1, 2, 3))]:
                if task == "time" and axis is not None:
                    continue

                def loss(x, axes=axes):
                    diff = (x - y).sum(axes).reshape(n, -1)
                    return (diff**2).sum(1) + diff.sum(1) ** 2

                a, b = loss(full), loss(p)
                rows.append(
                    dict(
                        split=split, task=task, control=control, brier=w @ a, reference=w @ b, **interval(dev, w, b - a)
                    )
                )
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "timeassign.csv", index=False)


if __name__ == "__main__":
    main()
