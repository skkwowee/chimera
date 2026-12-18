"""Replace postplant sequence forecasts while preserving conditional pair shares."""

import numpy as np
import pandas as pd
from hazard16 import GROUP
from history16 import OUT, development, load_forecasts
from order16 import interval, score, sequence, weights
from routeorder16 import geometry


def forecast(split, q, idx, truth):
    n = len(load_forecasts()[0])
    order = np.load(OUT / f"order-{split}-local.npz")
    data = np.load(OUT / f"fallcredit-{split}-local.npz")
    ready = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]

    q["counts"] = ready
    credit = ((data["joint"] - data["uniform"]) * data["value"].reshape(n, 2, 5, 5)).sum((2, 3))
    mass = ready[:, GROUP].sum(2)[:, ::-1]
    per_side = credit / mass.clip(min=1e-30)
    p = {}
    loss = {}
    for name, z in q.items():
        prob = ready.copy()
        prob[idx] = z[idx]
        np.testing.assert_allclose(prob.sum(1), 1, atol=1e-9)
        level = np.clip(order["base"] + ((prob - order["geometry"]) * order["values"]).sum(1), 0, 1)
        p[name] = np.clip(level + (per_side * prob[:, GROUP].sum(2)[:, ::-1]).sum(1), 0, 1)
        loss[name] = ((prob[idx] - truth) ** 2).sum(1)
    np.testing.assert_allclose(p["counts"], data["pred"], atol=1e-10, rtol=0)
    return p, loss


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    d, h, _, _ = development()
    ix, _, rays, (overlap, angle), fake = geometry(h)
    idx = ix[ix < n]
    w = weights(dev)
    wt = weights(dev.iloc[idx])
    y = dev.win.to_numpy()
    truth = np.eye(8)[sequence()[idx]]
    print(
        "postplant",
        len(idx),
        "multiple guards",
        (rays[: len(idx)].any(3).sum(1) >= 2).any(1).sum(),
        "same point",
        overlap[: len(idx)].any((1, 2)).sum(),
        "wide",
        (angle[: len(idx)] >= 1 / 3).any((1, 2)).sum(),
    )
    rows = []
    for split in ("teams", "maps"):
        q = dict(np.load(OUT / f"routeorder-{split}-local.npz"))
        p, loss = forecast(split, q, idx, truth)
        for a, b in [
            ("counts", "history"),
            ("counts", "route"),
            ("history", "route"),
            ("straight", "route"),
            ("route", "own"),
            ("swap", "own"),
            ("route", "sync"),
            ("shift", "sync"),
        ]:
            for task, frame, weight, l, r, cal in [
                ("sequence", dev.iloc[idx], wt, loss[a], loss[b], None),
                ("winner", dev, w, (p[a] - y) ** 2, (p[b] - y) ** 2, score(p[b], y, w)["ece"]),
                (
                    "postwin",
                    dev.iloc[idx],
                    wt,
                    (p[a][idx] - y[idx]) ** 2,
                    (p[b][idx] - y[idx]) ** 2,
                    score(p[b][idx], y[idx], wt)["ece"],
                ),
            ]:
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=a,
                        model=b,
                        reference=weight @ l,
                        brier=weight @ r,
                        ece=cal,
                        **interval(frame, weight, l - r),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "routescore.csv", index=False)
    print(out[(out.task != "postwin")].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
