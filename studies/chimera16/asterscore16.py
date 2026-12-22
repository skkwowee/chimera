"""Aster. Evaluate the entire recovery sequence, including no pickup.

Ground is a release with no carrier and known origin. Held counts all
known carriers including those retaining possession. First selects the
first eligible clock per round and group. Secondary controls preserve
predicted collection probability and swap collector distributions
among valid attacking teammates, or separate timing and safety from
identity. Zinnia forecasts only recovery on unheld clocks.
"""

import numpy as np
import pandas as pd
from asterpick16 import MAIN, OUT, SPLITS, TEST, data, development, labels, path
from cedarview16 import first
from rotateroute16 import bootstrap
from sumacbuy16 import calibrate


def read(t, s, key, source=path):
    with np.load(source(s, key)) as f:
        for k in ("e", "r"):
            np.testing.assert_array_equal(t[k], f[k])
        x = f["pred"].astype(float)
    return x[:, :20].reshape(-1, 5, 2, 2), x[:, 21]


def score(b, mark, j, drop):
    def loss(x, k):
        x = x.reshape(len(k), -1)
        p = np.c_[x, 1 - x.sum(1)]
        return 1 + (p * p).sum(1) - 2 * p[np.arange(len(k)), k]

    who = b["who"]
    late = b["acquire"] >= 64
    return dict(
        full=loss(j, mark),
        name=loss(j.sum((2, 3)), who),
        secure=loss(j[..., 1].sum(2), np.where(b["safe"], who, 5)),
        late=loss(j[:, :, 1].sum(2), np.where(late, who, 5)),
        pickup=(j.sum((1, 2, 3)) - (who < 5)) ** 2,
        alive=(j[..., 1].sum((1, 2)) - b["safe"]) ** 2,
        release=(drop - (b["release"] <= 128)) ** 2,
    )


def alter(a, key):
    if key == "shuffle":
        ok = a.sum((2, 3)) > 0
        order = np.where(ok, np.arange(5), 8).argsort(-1, kind="stable")
        rank = (order.argsort(-1) + 1) % ok.sum(-1, keepdims=True).clip(1)
        idx = np.where(ok, np.take_along_axis(order, rank, 1), np.arange(5))
        b = np.take_along_axis(a, idx[:, :, None, None], 1)
    else:
        b = a.sum(1, keepdims=True) * a.sum((2, 3), keepdims=True) / a.sum((1, 2, 3), keepdims=True).clip(1.0e-14)
    np.testing.assert_allclose(b.sum(1), a.sum(1), atol=1.0e-10)
    return b


def groups(t, b):
    ground = b["active"] & ~b["held"]
    groups = {}
    for label, mask in dict(
        ground=ground, held=b["held"], fatal=ground & (b["record"][:, 2] > 0), manual=ground & (b["record"][:, 2] == 0)
    ).items():
        ids = np.flatnonzero(mask)
        groups[label] = ids
        if label in ("ground", "held"):
            groups[label + "_first"] = ids[first(t["r"][ids], t["clock"][ids], -ids)]
    return groups


def main():
    t, b = data()
    d = development()[0]
    mark = labels(t, b)[0]
    masks = groups(t, b)
    stats = {k: bootstrap(d, t["r"][i]) for k, i in masks.items()}
    rows = []
    for s in (*SPLITS, "clean"):
        j, drop = read(t, s, "chain")
        a = score(b, mark, j, drop)
        with np.load(OUT / f"zinniaground-{s}-local.npz") as f:
            np.testing.assert_array_equal(t["e"], f["e"])
            old = f["pickup"]
        for key in (*MAIN[1:], "shuffle", "separate", "zinnia") + (TEST if s == "strict" else ()):
            if key == "zinnia":
                q = dict(pickup=(old - (b["who"] < 5)) ** 2)
            elif key in ("shuffle", "separate"):
                q = score(b, mark, alter(j, key), drop)
            else:
                q = score(b, mark, *read(t, s, key))
            for scope, i in masks.items():
                if scope.startswith("held") and key == "zinnia":
                    continue
                if scope in ("manual", "fatal") and (s != "strict" or key not in ("flat", "origin", "still", "zinnia")):
                    continue
                for task, v in q.items():
                    if task == "release" and not scope.startswith("held"):
                        continue
                    if task not in ("full", "pickup", "name") and ("first" in scope or key in ("shuffle", "separate")):
                        continue
                    if task == "pickup" and key in ("shuffle", "separate"):
                        continue
                    cal = {}
                    if task == "pickup" and key == "zinnia":
                        y = b["who"][i] < 5
                        weights = np.ones(len(i)) / len(i)
                        cal = dict(
                            base_ece=calibrate(y, old[i], weights)["ece10"],
                            ece=calibrate(y, j[i].sum((1, 2, 3)), weights)["ece10"],
                        )
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            ref=key,
                            n=len(i),
                            pickups=(b["who"][i] < 5).sum(),
                            base=v[i].mean(),
                            score=a[task][i].mean(),
                            **stats[scope](v[i] - a[task][i]),
                            **cal,
                        )
                    )
                    if scope == "ground" and task in ("full", "pickup") and key in ("flat", "zinnia", "still"):
                        print(s, key, task, v[i].mean(), a[task][i].mean(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "asterscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
