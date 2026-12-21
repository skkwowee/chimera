"""Conditional trade diagnostic for development projected lanes, any kill type.
The eventual killer and victim are given, so not a prospective kill alert.
Trade requires a distinct living ally killing the killer strictly later,
within two seconds and before round end. One trade can cover multiple kills.
Only cutoff geometry and coarse readiness enter fits. Wrong target cycles
living enemies, singletons unchanged. Series intervals use fixed predictions.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gaplanesmoke16 import design
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def features(h, r, a, v):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    item, ammo, reload = np.load(OUT / "readystate-local.npy")[:, -1].transpose(2, 0, 1)
    ready = (item >= 4) & (ammo > 0) & (reload == 0)
    ally = (np.arange(10) // 5 == v[:, None] // 5) & (np.arange(10) != v[:, None]) & live[r]
    l, k = np.where(ally)
    row = r[l]

    def pool(q):
        b = np.zeros(len(r))
        np.maximum.at(b, l, q)
        return b

    def near(m):
        return np.exp(-np.linalg.norm(x[row, k, :3] - x[row, m[l], :3], axis=1) / 700)

    base = np.c_[v < 5, ally.sum(1), pool(near(v)), pool(near(a)), x[r, a, 5], ready[r, a]]
    aim = np.exp(-degrees(x) / 20)
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -1]

    def enrich(m, sign):
        other = m[l]
        edge = k * 5 + other % 5
        p = grid[row, edge, sign]
        path = p.mean((1, 2, 3)) if sign >= 0 else p[:, 0, 0, 0]
        aligned = aim[row, k, other]
        seen = view[row, k, other]
        gun = ready[row, k]
        return np.c_[
            base,
            pool(seen),
            pool(aligned),
            pool(path),
            pool(path * aligned),
            pool(gun * path),
            pool(gun * aligned * path),
            pool(gun * near(v)),
        ]

    wrong = a.copy()
    for t in range(4, 0, -1):
        candidate = a // 5 * 5 + (a + t) % 5
        ok = live[r, candidate]
        wrong[ok] = candidate[ok]
    return (
        dict(distance=base, static=enrich(a, -1), forward=enrich(a, 0), reverse=enrich(a, 1), wrong=enrich(wrong, 0)),
        ally.any(1),
        a != wrong,
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    rows, i, j, _, _, _, masks = design(d, h)
    data = np.load(OUT / "outcomes-local.npz")
    death, killer = data["when"], data["who"]
    r = np.r_[rows, rows]
    a, v = np.r_[i, j], np.r_[j, i]
    dt = death[r, v]
    da = death[r, a]
    killed = (dt > 0) & (dt <= 192) & (killer[r, v] == a)
    keep = killed & ((da == 0) | (da > dt))
    print("kills", killed[r < n].sum(), "retained", keep[r < n].sum())
    quiet = np.tile(masks["quiet"], 2)[keep]
    r, a, v, dt, da = [s[keep] for s in [r, a, v, dt, da]]
    b = killer[r, a]
    y = (da > dt) & (da <= dt + 128) & (b >= 0) & (b // 5 == v // 5) & (b != v)
    assert (h[r[y], -1, b[y], 5] > 0).all()
    assert ((death[r[y], b[y]] == 0) | (death[r[y], b[y]] >= da[y])).all()
    forms, support, alternate = features(h, r, a, v)
    test = r < n
    groups = pd.factorize(d.series.iloc[:n])[0]
    count = groups.max() + 1
    boot = np.random.default_rng(16).multinomial(count, np.ones(count) / count, size=5000)
    output = []
    for split in ["teams", "maps"]:
        pred = {k: np.full(len(r), np.nan) for k in ["rate", *forms]}
        for _, name, tr, te in folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train, check = np.isin(r, tr), np.isin(r, te)
            if not check.any():
                continue
            assert np.isnan(pred["rate"][check]).all()
            pred["rate"][check] = y[train].mean()
            for key, z in forms.items():
                sc = StandardScaler()
                fit = LogisticRegression(C=0.05, max_iter=300).fit(sc.fit_transform(z[train]), y[train])
                pred[key][check] = fit.predict_proba(sc.transform(z[check]))[:, 1]
        assert all(np.array_equal(np.isfinite(p), test) for p in pred.values())
        for scope, select in dict(all=test, quiet=quiet, support=support, alternate=support & alternate).items():
            idx = test & select
            g = groups[r[idx]]
            mass = boot @ np.bincount(g, minlength=count)
            for key, ref in [
                ("rate", "rate"),
                ("distance", "rate"),
                ("forward", "distance"),
                ("forward", "wrong"),
                ("forward", "reverse"),
                ("forward", "static"),
            ]:
                loss = (y[idx] - pred[key][idx]) ** 2
                change = (y[idx] - pred[ref][idx]) ** 2 - loss
                delta = np.bincount(g, change, minlength=count)
                draws = boot @ delta
                low, high = np.quantile(draws[mass > 0] / mass[mass > 0], [0.025, 0.975])
                output.append(
                    dict(
                        split=split,
                        scope=scope,
                        lanes=((rows < n) & (masks["quiet"] if scope == "quiet" else True)).sum()
                        if scope in ("all", "quiet")
                        else None,
                        kills=idx.sum(),
                        trades=y[idx].sum(),
                        series=len(np.unique(g)),
                        with_support=support[idx].sum(),
                        median_trade_seconds=np.median((da - dt)[idx & y]) / 64,
                        model=key,
                        ref=ref,
                        forecast=pred[key][idx].mean(),
                        brier=loss.mean(),
                        gain=change.mean(),
                        low=low,
                        high=high,
                        improved=(delta > 0).sum(),
                    )
                )
    out = pd.DataFrame(output)
    out.to_csv(OUT / "gaplanetrade.csv", index=False)
    print(out.query("scope in ('all','quiet')").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
