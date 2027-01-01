"""Does opposite-site support add to pressure or killer location? Development only."""

import time

import numpy as np
import pandas as pd
from worldrelayanchor16 import OUT, context, data, distances, fit, inputs


def run():
    obs = inputs()
    d, state, real, _, code, _ = data(obs)
    route, line = distances(d, obs[1])
    n = len(d)
    t = np.arange(n)
    k = d.k.to_numpy()
    ct = k >= 5
    sign = np.where(ct, -1, 1)
    site = route[:, :5].max(1).argmax(1)
    far = context(route, k, True)
    pressure = far[:, :2]
    killer = far[:, 4]

    def support(v):
        g = v[:, 5:].copy()
        g[t[ct], k[ct] - 5] = 0
        return g

    guards = support(route)
    rank = guards.max(1)
    near = rank[t, site]
    opposite = rank[t, 1 - site]
    assert np.allclose(opposite * sign, far[:, 3])
    guard = guards[t, :, 1 - site].argmax(1)
    rotation = guards[t, guard, site] * sign
    direct = support(line)[t, :, 1 - site].max(1)

    def block(a):
        return np.c_[np.maximum(killer, a) * sign, a * sign, killer * (1 - a) * abs(pressure[:, 1])]

    np.testing.assert_allclose(block(opposite), far[:, [2, 3, 5]])
    base = np.c_[np.ones(n), state, real[:, 9]]
    s = np.unique(d.series, return_inverse=True)[1]
    y = d.win.to_numpy(copy=True)
    trade = (code == 3).astype(float)
    teams = d.demo.map(lambda name: sorted(name.rsplit("-", 2)[0].split("-vs-")))
    strata = d.groupby(["map", site, ct, (d.age >= 45).to_numpy()]).ngroup().to_numpy()
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    denom = boot(np.ones(n))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", teams.map("|".join).to_numpy())]:
        predictions = {}
        rng = np.random.default_rng(1601)
        singleton = 0
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                held = set(teams[te].explode())
                tr &= teams.map(held.isdisjoint).to_numpy()
                assert held.isdisjoint(teams[tr].explode())
            sub = s % 5
            inner = [(tr & (sub != j), tr & (sub == j)) for j in np.unique(sub[tr])]
            risk = fit(base, trade, None, s, masks=inner + [(tr, te)])
            assert np.isfinite(risk[tr | te]).all()
            b = np.c_[base, 10 * np.nan_to_num(risk)]
            p = np.c_[b, pressure]
            anchor = np.c_[p, killer]
            full = np.c_[anchor, block(opposite)]
            variants = dict(
                risk=b,
                pressure=p,
                killer=anchor,
                far=full,
                rotation=np.c_[full, rotation],
                direct=np.c_[anchor, block(direct)],
                near=np.c_[p, near * sign],
                independent=np.c_[anchor, np.sort(rank, axis=1) * sign[:, None]],
                support=np.c_[p, opposite * sign],
            )
            groups = []
            for mask in (tr, te):
                for value in np.unique(strata[mask]):
                    ix = np.flatnonzero(mask & (strata == value))
                    if len(ix) > 1:
                        groups.append(ix)
                    elif mask is te:
                        singleton += 1
            for rep in range(8):
                donor = t.copy()
                for ix in groups:
                    order = rng.permutation(ix)
                    donor[order] = np.roll(order, 1)
                assert (
                    np.array_equal(strata[donor], strata)
                    and np.array_equal(te[donor], te)
                    and np.array_equal(tr[donor], tr)
                )
                variants[f"shuffle{rep}"] = np.c_[anchor, block(opposite[donor])]
                variants[f"null{rep}"] = np.c_[p, opposite[donor] * sign]
            for name, x in variants.items():
                pred = fit(x, y, None, s, masks=[(tr, te)])
                predictions.setdefault(name, np.full(n, np.nan))[te] = pred[te]
            time.sleep(0.02)
        losses = {name: (p - y) ** 2 for name, p in predictions.items()}
        losses["shuffle"] = np.mean([losses.pop(f"shuffle{i}") for i in range(8)], axis=0)
        losses["permuted"] = np.mean([losses.pop(f"null{i}") for i in range(8)], axis=0)
        assert all(np.isfinite(v).all() for v in losses.values())
        for name, loss in losses.items():
            ref = dict(
                risk="risk",
                pressure="risk",
                killer="pressure",
                support="pressure",
                near="support",
                permuted="support",
                far="killer",
            ).get(name, "far")
            diff = loss - losses[ref]
            low, high = np.quantile(boot(diff) / denom, [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=name,
                    ref=ref,
                    n=n,
                    singletons=singleton,
                    brier=loss.mean(),
                    delta=diff.mean(),
                    low=low,
                    high=high,
                )
            )
        print(pd.DataFrame(rows[-len(losses) :]).to_string(index=False), flush=True)
    out = pd.DataFrame(rows)
    prev = pd.read_csv(OUT / "worldrelayanchor16_scores.csv")
    np.testing.assert_allclose(out[out.model == "far"].brier, prev[prev.model == "far_risk"].brier, atol=1e-7)
    out.to_csv(OUT / "worldrelayrotation16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
