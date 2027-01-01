"""Nested opening probabilities and local support for pre-damage T win."""

import numpy as np
import pandas as pd
from worldrelayarrow16 import direction
from worldrelaychoice16 import OUT, choice, context, fit, observations
from worldrelaypov16 import outcomes


def field(bank, x, i, j, line, proj, angle, fire):
    _, selected, models = context(bank, x, i, j, line, proj, angle, fire)
    a, b = np.divmod(np.arange(25), 5)
    b += 5
    slot = np.arange(10)
    access = np.maximum(line, proj[:, :2].max(1)) * np.exp(-angle / 16)

    def support(actor, target):
        helper = (slot // 5 == actor[:, None] // 5) & (slot != actor[:, None])
        dist = np.linalg.norm(x[:, actor, None, :3] - x[:, None, :, :3], axis=3)
        return np.stack(
            [(helper * np.exp(-dist / 500)).max(2), (helper * access[:, :, target].transpose(0, 2, 1)).max(2)], 2
        )

    z = models["forward"]
    edge = np.concatenate(
        [
            (x[:, a, 5:8] - x[:, b, 5:8]) / [100, 100, 5000],
            support(a, b) - support(b, a),
            z[:, :25, 2:-2:2] - z[:, :25, 3:-2:2],
        ],
        2,
    )
    resources = (x[:, :5, 5:8] - x[:, 5:, 5:8]).sum(1) / [100, 100, 5000]
    base = np.c_[np.ones(len(x)), bank["forward"][:, 2], resources, edge.mean(1), edge.max(1) + edge.min(1)]
    return base, edge, z


def run():
    d, (base, edge, z), lag, _, _ = observations(range_grid=True, field=field)
    r = d.key.to_numpy()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    _, idx, count = np.unique(r, return_inverse=True, return_counts=True)
    w = 1 / count[idx]
    label = d.opening_pair_label.to_numpy()
    y = np.where(lag > 192, 26, np.where((lag < 16) | (label < 0), 25, label))
    win = d.win.to_numpy()
    shooter = outcomes(r, y)[0]
    base = np.c_[base, pd.get_dummies(d["map"], dtype=float).to_numpy()]
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        records = {}
        check = np.zeros((len(y), 25))
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            ids = np.flatnonzero(tr | te)
            train = tr[ids]
            test = te[ids]
            g = s[ids] % 4
            masks = [(train, test)] + [(train & (g != h), train & (g == h)) for h in np.unique(g[train])]
            assert all(not np.isin(s[ids][a], s[ids][b]).any() for a, b in masks)
            x = z[ids]
            wide = choice(x, y[ids], w[ids], masks)[:, :25]
            v = np.delete(x[:, :25], -2, axis=2)
            _, beta = fit(
                v[np.arange(len(ids)), y[ids].clip(max=24)],
                lag[ids] <= 64,
                None,
                s[ids],
                masks=[(a & (y[ids] < 25), b) for a, b in masks],
                sample_weight=w[ids],
                coefficients=True,
            )
            early = wide / (1 + np.exp(-np.einsum("npc,nc->np", v, beta)))
            check[te] = early[test]
            dif = np.concatenate([np.ones_like(v[:, :, :1]), x[:, :25, 2:-2:2] - x[:, :25, 3:-2:2]], 2)
            side = direction(dif, y[ids], shooter[ids], w[ids], s[ids], masks)
            direct = base[ids]

            def forecast(p, features=edge[ids], side=side):
                return np.c_[p.sum(1), (p * (2 * side - 1)).sum(1), np.einsum("np,npc->nc", p, features)]

            wrong = np.roll(edge[ids].reshape(len(ids), 5, 5, -1), (1, 1), axis=(1, 2)).reshape(len(ids), 25, -1)
            features = dict(
                direct=direct,
                side=np.c_[direct, forecast(wide)[:, :2]],
                support=np.c_[direct, forecast(wide)[:, [0, 1, 5, 6]]],
                shrunk=np.c_[direct, 0.25 * forecast(wide), 0.25 * forecast(early)],
                wide=np.c_[direct, forecast(wide)],
                early=np.c_[direct, forecast(early)],
                both=np.c_[direct, forecast(wide), forecast(early)],
                swap=np.c_[direct, forecast(wide, wrong), forecast(early, wrong)],
            )
            for name, a in features.items():
                if name not in records:
                    records[name] = np.full(len(y), np.nan)
                records[name][te] = fit(a, win[ids], None, s[ids], masks=[(train, test)], sample_weight=w[ids])[test]
        target = np.where((y < 25) & (lag <= 64), y, 25)
        score = np.average(((np.c_[check, 1 - check.sum(1)] - np.eye(26)[target]) ** 2).sum(1), weights=w)
        old = pd.read_csv(OUT / "worldrelayshortpair16_scores.csv")
        np.testing.assert_allclose(score, old[(old.split == split) & (old.model == "factored")].brier, atol=1e-7)
        for name, ref in [
            ("side", "direct"),
            ("support", "side"),
            ("shrunk", "direct"),
            ("wide", "direct"),
            ("early", "direct"),
            ("both", "direct"),
            ("both", "wide"),
            ("both", "swap"),
        ]:
            loss = (records[name] - win) ** 2
            delta = loss - (records[ref] - win) ** 2
            lo, hi = np.quantile(boot(w * delta) / boot(w), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=name,
                    ref=ref,
                    brier=np.average(loss, weights=w),
                    baseline=np.average(loss - delta, weights=w),
                    delta=np.average(delta, weights=w),
                    low=lo,
                    high=hi,
                )
            )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "worldrelayworth16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
