"""Cross-fitted return risk and CT isolation at opening death. Development only."""

import time

import numpy as np
import pandas as pd
from worldpreaim16 import fit
from worldrelayimpact16 import OUT, data, inputs
from worldsiteaccess16 import distances


def context(v, k, flip=False):
    t = np.arange(len(k))
    site = v[:, :5].max(1).argmax(1)
    target = 1 - site if flip else site
    ct = k >= 5
    pressure = np.sort(v[t, :5, site], axis=1)[:, -2:]
    guards = v[t, 5:, target].copy()
    closest = guards.max(1)
    guards[t[ct], k[ct] - 5] = 0
    support = guards.max(1)
    killer = v[t, k, target] * ct
    isolation = killer * (1 - support) * pressure[:, 1]
    sign = np.where(ct, -1, 1)
    return np.c_[pressure * sign[:, None], closest * sign, support * sign, killer, isolation]


def run():
    obs = inputs()
    d, state, real, _, code, _ = data(obs)
    route, line = distances(d, obs[1])
    n = len(d)
    k = d.k.to_numpy()
    site = context(route, k)
    opposite = context(route, k, True)
    direct = context(line, k)
    base = np.c_[np.ones(n), state, real[:, 9]]
    s = np.unique(d.series, return_inverse=True)[1]
    y = d.win.to_numpy(copy=True)
    trade = (code == 3).astype(float)
    assert trade.sum() == 70 and n == 1749
    teams = d.demo.map(lambda name: sorted(name.rsplit("-", 2)[0].split("-vs-")))
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    denom = boot(np.ones(n))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", teams.map("|".join).to_numpy())]:
        predictions = {}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                held = set(teams[te].explode())
                tr &= teams.map(held.isdisjoint).to_numpy()
                assert held.isdisjoint(teams[tr].explode())
            sub = s % 5
            inner = [(tr & (sub != j), tr & (sub == j)) for j in np.unique(sub[tr])]
            assert all((a <= tr).all() and (b <= tr).all() and trade[a].sum() > 0 for a, b in inner)
            risk = fit(base, trade, None, s, masks=inner + [(tr, te)])
            assert np.isfinite(risk[tr | te]).all()
            risk = np.nan_to_num(risk) * 10
            variants = dict(
                base=base,
                risk=np.c_[base, risk],
                site=np.c_[base, site],
                line=np.c_[base, direct],
                flipped=np.c_[base, opposite],
                far_risk=np.c_[base, opposite, risk],
                dual=np.c_[base, site, opposite[:, 2:], risk],
                pooled=np.c_[base, (site + opposite) / 2, risk],
                both=np.c_[base, site, risk],
                interaction=np.c_[base, site, risk, site[:, -1] * risk],
                other_site=np.c_[base, site, risk, opposite[:, -1], opposite[:, -1] * risk],
            )
            for name, x in variants.items():
                p = fit(x, y, None, s, masks=[(tr, te)])
                predictions.setdefault(name, np.full(n, np.nan))[te] = p[te]
            predictions.setdefault("trade", np.full(n, np.nan))[te] = risk[te] / 10
            time.sleep(0.02)
        trade_prob = predictions.pop("trade")
        for name, p in predictions.items():
            assert np.isfinite(p).all()
            ref = {
                "far_risk": "risk",
                "dual": "far_risk",
                "pooled": "far_risk",
                "both": "site",
                "interaction": "both",
                "other_site": "both",
                "line": "site",
                "flipped": "site",
            }.get(name, "base")
            loss = (p - y) ** 2
            diff = loss - (predictions[ref] - y) ** 2
            lo, hi = np.quantile(boot(diff) / denom, [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=name,
                    ref=ref,
                    n=n,
                    brier=loss.mean(),
                    delta=diff.mean(),
                    low=lo,
                    high=hi,
                    expected=p.sum(),
                    wins=y.sum(),
                    trade_brier=((trade_prob - trade) ** 2).mean(),
                    trade_expected=trade_prob.sum(),
                )
            )
        print(pd.DataFrame(rows[-len(predictions) :]).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldrelayanchor16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
