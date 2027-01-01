"""Nested conversion and manpower predictions at pre-opening clocks."""

import numpy as np
import pandas as pd
from estuarygrid16 import read
from worldrelayworth16 import OUT, choice, direction, field, fit, observations, outcomes


def labels(d, r, y, lag, shooter):
    grid = read()
    lookup = {(k, t): j for j, (k, t) in enumerate(zip(grid["r"], grid["tick"] - grid["start"], strict=True))}
    ids = np.array([lookup[(k, int(64 * sec))] for k, sec in zip(r, d.seconds, strict=True)])
    end = grid["remaining"][ids]
    tick = grid["tick"][ids]
    valid = (y < 25) & (shooter >= 0)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    conversion = np.zeros(len(y), int)
    alive = np.zeros(len(y), int)
    net = np.zeros(len(y), int)
    traded = np.zeros(len(y), bool)
    for l in np.flatnonzero(valid):
        lo, hi = np.searchsorted(log[:, 0], [r[l], r[l] + 1])
        _, t, p, v, gun, kind, _ = log[lo:hi].T
        dt = t - tick[l]
        stop = min(end[l], lag[l] + 192)
        dead = (kind == 1) & (dt > 0) & (dt <= stop) & (v >= 0) & (v < 10)
        assert np.unique(v[dead]).size == dead.sum()
        net[l] = sum(dead & (v >= 5)) - sum(dead & (v < 5))
        a = shooter[l]
        b = y[l] % 5 + 5 if a < 5 else y[l] // 5
        kill = dead & (p == a) & (v == b) & (gun == 1) & (dt >= lag[l])
        if kill.any():
            conversion[l] = 1 if a < 5 else -1
            if not (dead & (v == a)).any():
                alive[l] = conversion[l]
            traded[l] = (
                dead & (v == a) & (dt > dt[kill].min()) & (gun == 1) & (p >= 0) & (p < 10) & (p // 5 != a // 5)
            ).any()
    print(
        "valid, truncated, converted, retained, traded, net nonzero",
        valid.sum(),
        sum(valid & (end < lag + 192)),
        sum(abs(conversion)),
        sum(abs(alive)),
        traded.sum(),
        sum(net != 0),
    )
    return dict(convert=conversion, retained=alive, net=np.sign(net))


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
    targets = labels(d, r, y, lag, shooter)
    base = np.c_[base, pd.get_dummies(d["map"], dtype=float).to_numpy()]
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        records = {}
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
            dif = np.concatenate([np.ones_like(x[:, :25, :1]), x[:, :25, 2:-2:2] - x[:, :25, 3:-2:2]], 2)
            side = direction(dif, y[ids], shooter[ids], w[ids], s[ids], masks)
            direct = base[ids]
            prior = np.c_[direct, wide.sum(1), (wide * (2 * side - 1)).sum(1)]
            features = dict(direct=direct, side=prior)
            valid = (y[ids] < 25) & (shooter[ids] >= 0)
            for name, target in targets.items():
                design = np.concatenate([np.ones_like(dif[:, :, :1]), edge[ids], x[:, :25, 1:2]], axis=2)
                prob = []
                for sign in [1, -1]:
                    _, coef = fit(
                        design[np.arange(len(ids)), y[ids].clip(max=24)],
                        target[ids] == sign,
                        None,
                        s[ids],
                        masks=[(a & valid, b) for a, b in masks],
                        sample_weight=w[ids],
                        coefficients=True,
                    )
                    prob.append(1 / (1 + np.exp(-np.einsum("npc,nc->np", design, coef))))
                delta = prob[0] - prob[1]
                features[name] = np.c_[prior, (wide * delta).sum(1)]
                if name == "net":
                    wrong = np.roll(delta.reshape(-1, 5, 5), (1, 1), axis=(1, 2)).reshape(-1, 25)
                    features["swap"] = np.c_[prior, (wide * wrong).sum(1)]
                    features["all"] = np.c_[features["net"], features["convert"][:, -1], features["retained"][:, -1]]
            for name, a in features.items():
                if name not in records:
                    records[name] = np.full(len(y), np.nan)
                records[name][te] = fit(a, win[ids], None, s[ids], masks=[(train, test)], sample_weight=w[ids])[test]
        for name, ref in [
            ("side", "direct"),
            ("convert", "side"),
            ("retained", "side"),
            ("net", "side"),
            ("net", "swap"),
            ("all", "side"),
            ("all", "direct"),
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
    old = pd.read_csv(OUT / "worldrelayworth16_scores.csv")
    for key in ["brier", "baseline"]:
        np.testing.assert_allclose(df[df.model == "side"][key], old[old.model == "side"][key], atol=1e-7)
    print(df.to_string(index=False))
    df.to_csv(OUT / "worldrelaynet16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
