"""Spodumene. Did cover arrive before the next incoming gun hit?

Primary is Brier at 10,289 nonfatal injury clocks on the pair just
observed. Include every such clock, including cases without a second
shot. Also score every supported live pair and first injury per round.
A trade and intervention are disjoint. Intervals resample series with
fixed predictions, with no multiplicity correction. Development only.
"""

import numpy as np
import pandas as pd
from allanitescore16 import v
from prehnitescore16 import boot, data, price, read, risks
from spodumenenet16 import OUT, SPLIT, TEST, K, V, clocks, path


def observed(z):
    t = z["t"]
    n = len(t["r"])
    r = np.arange(n)
    live = t["live"]
    active = (live.reshape(n, 2, 5).sum(2)[:, V // 5] > 1) & live[:, V] & live[:, K]
    who = z["labels"]["who"][:, K]
    ally = (who < 12) & (who % 6 < 5) & (who % 6 != V % 5)
    before = active & ally & (t["dt"][:, K] < clocks(t)[:, V])
    returned = z["labels"]["returned"]
    assert not (returned & ~active).any() and not (returned & before).any()
    down = z["labels"]["death"][:, V]
    label = np.stack([before & ~down, before & down, returned], -1)
    j = t["hero"]
    edge = 5 * j + t["threat"] % 5
    idx = np.flatnonzero(active[r, edge])
    assert len(idx) == 10289
    np.testing.assert_array_equal(live[r, j], active[r, edge])
    np.testing.assert_array_equal(ally[idx, edge[idx]], t["outcome"][idx] >= 2)
    np.testing.assert_array_equal(returned[idx, edge[idx]], t["outcome"][idx] == 3)
    first = idx[v.first(t["r"][idx], t["clock"][idx], -idx)]
    wait = z["wait"][r, j] > 8
    other = idx[wait[idx]]
    masks = dict(
        wounded=idx,
        first=first,
        locked=other,
        healthy=idx[z["hp"][idx, j[idx]] > 0.30],
        fragile=idx[z["hp"][idx, j[idx]] <= 0.30],
        all=r,
    )
    return dict(active=active, label=label, edge=edge, masks=masks)


def score(d, a):
    y = d["label"]
    active = d["active"]
    err = a.astype(float) - y
    assert not a[~active].any()
    assert (a >= 0).all() and a.sum(2).max() <= 1.0001
    out = dict(
        before=err[:, :, :2].sum(2) ** 2,
        survives=err[:, :, 0] ** 2,
        falls=err[:, :, 1] ** 2,
        trade=err[:, :, 2] ** 2,
        any=err.sum(2) ** 2,
        four=(err**2).sum(2) + err.sum(2) ** 2,
    )
    return out


def main():
    z = data()
    d = observed(z)
    masks = d["masks"]
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []

    def record(s, k, a, b, scope, i, task):
        u, w = a[i], b[i]
        if u.ndim == 2:
            if scope == "all":
                den = d["active"][i].sum(1).clip(1)
                u, w = u.sum(1) / den, w.sum(1) / den
            else:
                key = np.arange(len(i)), d["edge"][i]
                u, w = u[key], w[key]
        rows.append(
            dict(split=s, scope=scope, ref=k, task=task, n=len(i), score=u.mean(), base=w.mean(), **stats[scope](w - u))
        )

    for s in SPLIT:
        p = read(z, s, "chain", path)
        joint = read(z, s, "joint", path)
        q = score(d, p["chain"])
        refs = {k: score(d, p[k]) for k in ("direct", "product")}
        refs["prior"] = dict(trade=(p["previous"] - d["label"][:, :, 2]) ** 2)
        refs["joint"] = score(d, joint["chain"])
        if s == "strict":
            for k in TEST:
                refs[k] = score(d, read(z, s, k, path)["chain"])
        table = price(z, s)[0]
        for a in [p, joint]:
            assert (a["chain"][:, :, 1:].sum(2) <= a["joint"] + 2e-5).all()
            # TF32 matmul and the normalized casualty sum differ at
            # near-certain death. Project conditional wounds back into
            # survival support without changing any casualty predictions.
            survive = 1 - a["death"].astype(float)
            assert (a["wound"] - survive).max() < 2e-4
            a["wound"] = np.minimum(a["wound"], survive)
            a["cost"] = np.minimum(a["cost"], a["wound"])
        q.update(risks(z, p, table) | {"trade": q["trade"]})
        refs["joint"].update(risks(z, joint, table) | {"trade": refs["joint"]["trade"]})
        for k, b in refs.items():
            for scope, i in masks.items():
                if k in TEST and scope not in ("all", "wounded", "first"):
                    continue
                for task, u in b.items():
                    record(s, k, q[task], u, scope, i, task)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "spodumenescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='wounded' and task=='before' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
