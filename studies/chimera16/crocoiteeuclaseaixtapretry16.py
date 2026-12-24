"""Predict another defuse attempt and CT victory at the first early release."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapfinish16 import OUT, compare, data, folds, grid, rounds, store


def main():
    b, d, src, n, _ = data()
    with np.load(store("tap")) as a:
        take = a["actual"]
        o = {k: a[k][take] for k in a.files}

    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = dict(zip(code[n["r"]], src, strict=True))
    mapped = np.array([lookup[c] for c in code[n["r"]]])
    for (_, tr, te), (_, m, f) in zip(folds(b, src), folds(b, mapped), strict=True):
        assert (tr == m).all() and (te == f).all()
    lookup_r = {r: i for i, r in enumerate(o["r"])}
    rec = []
    for rid, start, _, x, e in rounds(d):
        if rid not in lookup_r:
            continue
        i = lookup_r[rid]
        t = o["tick"][i] - start
        u = o["j"][i]
        active = (x[:, 5:, 0] > 0) & (x[:, 5:, 1] > 0)
        assert active[t, u - 5]
        off = np.flatnonzero(~active[t:, u - 5])
        if not len(off) or off[0] >= 64:
            continue
        s = t + off[0]
        assert not e[t : s + 1, u, 2].any()
        if active[s].any() or not (x[s, 5:, 0] > 0).any():
            continue
        later = np.flatnonzero(active[s + 1 :].any(1))
        first = s + 1 + later[0] if len(later) else len(x)
        role = 5 + active[first].argmax() if len(later) else -1
        rec.append((i, s - t, x[s], x[s - 16], e[s - 15 : s + 1, :, 4].any(0), role, first - s if len(later) else -1))
    i, lag, f, old, gun, role, delta = map(np.array, zip(*rec, strict=True))
    r = o["r"][i]
    j = np.arange(len(r))
    u = o["j"][i]
    retry = role >= 0
    win = 1 - d.win.to_numpy()[r]
    assert (win <= retry).all()
    y = np.c_[retry, role == u, retry & (role != u), win].astype(float)
    live = f[:, :, 0] > 0
    allies = live[:, 5:] & (u[:, None] != np.arange(5, 10))
    print(len(r), y.sum(0), "supported", allies.any(1).sum(), "delay", np.median(delta[retry]), flush=True)
    print([(g.sum(), win[g].sum()) for g in [role == u, retry & (role != u), ~retry]], flush=True)
    for mask in [allies.any(1), delta >= 16, delta >= 64]:
        print("n, retry, same, other, win", mask.sum(), y[mask].sum(0))
    hp = f[:, :, 0] / 100
    dist = np.linalg.norm(f[:, :, 2:5] - o["bomb"][i, None], axis=2)
    near = np.exp(-dist / 400) * live
    speed = np.linalg.norm(f[:, :, 2:5] - old[:, :, 2:5], axis=2) * live / 64
    state = np.c_[
        live[:, :5].sum(1),
        live[:, 5:].sum(1),
        hp[:, :5].sum(1),
        hp[:, 5:].sum(1),
        (o["age"][i] + lag) / 640,
        lag / 64,
        near[:, :5].max(1),
        near[:, 5:].max(1),
        speed[:, :5].max(1),
        gun[:, :5].any(1),
        (o["kit"][i, 5:] * live[:, 5:]).any(1),
    ]

    def features(a):
        other = live[:, 5:] & (a[:, None] != np.arange(5, 10))
        return np.c_[
            state,
            near[j, a],
            hp[j, a],
            o["kit"][i, a] * live[j, a],
            speed[j, a],
            (near[:, 5:] * other).max(1),
            (speed[:, 5:] * other).max(1),
        ]

    swap = np.where(allies.any(1), 5 + allies.argmax(1), u)
    rows = []
    for k, tr, te in folds(b, np.array([lookup[c] for c in code[r]])):
        assert not tr[te, j].any()
        loss = {"rate": ((tr @ y / tr.sum(1)[:, None])[te] - y) ** 2}
        wins = {}
        for name, x0 in dict(state=state, roles=features(u), swap=features(swap)).items():
            pen = np.full((len(tr), x0.shape[1] + 1), 15.0)
            pen[:, :9] = 5
            p = np.stack([grid(x0, label * 0.998 + 0.001, tr, pen)[te, j] for label in y.T], 1)
            loss[name] = (p - y) ** 2
            cond = grid(x0, win * 0.998 + 0.001, tr & retry, pen)[te, j]
            wins[name] = loss[name][:, 3:]
            wins[name + "path"] = ((p[:, 0] * cond - win) ** 2)[:, None]
        for scope, m in dict(all=r >= 0, supported=allies.any(1)).items():
            compare(
                rows,
                d,
                r,
                m,
                0,
                scope,
                k[:-1],
                loss,
                [("state", "rate"), ("roles", "state"), ("roles", "swap")],
                ["retry", "same", "other", "win"],
            )
            compare(rows, d, r, m, 0, scope, k[:-1], wins, [("rolespath", "roles"), ("statepath", "state")], ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapretry.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
