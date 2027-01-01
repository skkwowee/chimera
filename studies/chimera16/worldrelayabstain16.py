"""Separate off-pair emissions and test a competing opening gate."""

import numpy as np
import pandas as pd
from worldrelaycrossing16 import false_cut, first, fit, threshold
from worldrelayfield16 import OUT, context, observations


def run():
    d, bank, lag, pair, _ = observations(range_grid=True, field=context)
    r = d.key.to_numpy()
    t = d.seconds.to_numpy()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    keys, index, count = np.unique(r, return_inverse=True, return_counts=True)
    weights = 1 / count[index]
    y = pair & (lag >= 16) & (lag <= 192)
    other = ~pair & (lag <= 192)
    assert len(np.unique(r[y])) == 285 and not (other & y).any()
    field = bank["split"]
    cues = bank["sounds"]
    features = dict(geometry=field, gun=cues[:, :-1], step=np.c_[field, cues[:, -1]], both=cues)
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    rows = []
    alerts = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        preds = {k: np.full(len(s), np.nan) for k in ["pair", *features]}
        calls = {
            (name, policy): np.zeros(len(s), bool)
            for name in ["pair", "soft", "veto", "joint", "active"]
            for policy in ["sixth", "false5"]
        }
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            ids = np.flatnonzero(tr | te)
            train = tr[ids]
            test = te[ids]
            inner = s[ids] % 4
            masks = [(train, test)] + [(train & (inner != g), train & (inner == g)) for g in np.unique(inner[train])]
            out = {}
            for name, x in dict(pair=bank["pair"], **features).items():
                label = y if name == "pair" else other
                out[name] = fit(x[ids], label[ids], None, s[ids], masks=masks, sample_weight=weights[ids])
                preds[name][te] = out[name][test]
            p = out["pair"]
            q = out["both"]
            active = fit(cues[ids], lag[ids] <= 192, None, s[ids], masks=masks, sample_weight=weights[ids])
            # Policy scores only. Raw pair probabilities supply expected hits.
            for name, score in dict(
                pair=p, soft=p * (1 - q), veto=np.where(p >= q, p, -1), joint=p * (1 - q) * active, active=p * active
            ).items():
                for policy, cut in [
                    ("sixth", threshold(r[tr], score[train], 6)),
                    ("false5", false_cut(r[tr], t[tr], score[train], y[tr])),
                ]:
                    calls[name, policy][te] = first(r[te], t[te], score[test], max(0, cut))
        assert all(np.isfinite(p).all() for p in preds.values())
        for name, ref in [
            ("geometry", "geometry"),
            ("gun", "geometry"),
            ("step", "geometry"),
            ("both", "geometry"),
            ("both", "gun"),
            ("both", "step"),
        ]:
            loss = (preds[name] - other) ** 2
            delta = loss - (preds[ref] - other) ** 2
            lo, hi = np.quantile(boot(weights * delta) / boot(weights), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=name,
                    ref=ref,
                    brier=np.average(loss, weights=weights),
                    delta=np.average(delta, weights=weights),
                    low=lo,
                    high=hi,
                )
            )
        for (name, policy), c in calls.items():
            hit = c & y
            assert c.sum() == len(np.unique(r[c]))
            diff = hit.astype(int) - (calls["pair", policy] & y)
            lo, hi = np.quantile(boot(diff), [0.025, 0.975])
            alerts.append(
                dict(
                    split=split,
                    model=name,
                    policy=policy,
                    calls=c.sum(),
                    expected=preds["pair"][c].sum(),
                    hits=hit.sum(),
                    wrong=sum(c & other),
                    late=sum(c & pair & (lag < 16)),
                    quiet=sum(c & (lag > 192)),
                    half=sum(hit & (lag >= 32)),
                    lead=np.median(lag[hit]),
                    missed=285 - hit.sum(),
                    false100=100 * sum(c & ~y) / len(keys),
                    delta=diff.sum(),
                    low=lo,
                    high=hi,
                )
            )
    df = pd.DataFrame(rows)
    a = pd.DataFrame(alerts)
    ref = pd.read_csv(OUT / "worldrelayfield16_scores.csv")
    for name, key in [("geometry", "split"), ("both", "sounds")]:
        np.testing.assert_allclose(
            df[(df.model == name) & (df.ref == "geometry")].brier,
            ref[(ref.task == "other") & (ref.model == "direct") & (ref.features == key) & (ref.ref == "pair")].brier,
            atol=1e-7,
        )
    old = pd.read_csv(OUT / "worldrelayhazard16_scores.csv")
    for key in ["hits", "calls", "expected"]:
        np.testing.assert_allclose(
            a[a.model == "pair"][key], old[(old.task == "wide") & (old.model == "direct")][key], atol=1e-7
        )
    print(df.to_string(index=False))
    print(a.to_string(index=False))
    df.to_csv(OUT / "worldrelayabstain16_scores.csv", index=False, float_format="%.8f")
    a.to_csv(OUT / "worldrelayabstain16_alerts.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
