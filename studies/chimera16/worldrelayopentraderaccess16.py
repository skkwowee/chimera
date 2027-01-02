"""Site access at first death and the ten-second plant window."""

import numpy as np
import pandas as pd
from history16 import DEST
from worldchaincarrier16 import distances, possession
from worldrelayopentraderrace16 import OUT, inputs, logistic


def access(*, history=False):
    d, side, state, _, _ = inputs(64)
    r = d.index.to_numpy()
    with np.load(OUT / "exactgrid-local.npz") as f:
        ix = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][ix], r)
        x = f["x"][ix, np.flatnonzero(f["offsets"] == 0).item()]
        t, clock, k, v, end = [f[c][ix] for c in ("tick", "clock", "killer", "victim", "remaining")]
    d = d.assign(kill_row=r, kill_tick=t, fallen=v)
    c4 = possession(d, k, x)
    live = x[:, :, 5] > 0
    assert not (c4 & ~live).any()
    has = c4.any(1)
    eligible = end >= 32
    plant = np.zeros(len(d), bool)
    for (series, demo), ids in d.groupby(["series", "demo"]).indices.items():
        stamps = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")[d["round"].to_numpy()[ids] - 1, 0]
        lag = stamps - clock[ids] * 64
        assert (lag[np.isfinite(lag)] > 0).all()
        eligible[ids] &= ~(lag <= 32)
        plant[ids] = (lag <= 640) & (lag <= end[ids])
    route, line = distances(d, x)
    row = np.arange(len(d))
    carrier = c4.argmax(1)
    peer = (live[:, :5] & ~c4[:, :5]).argmax(1)
    assert (peer[has] != carrier[has]).all()

    def block(dist, a, flip=False):
        bomb = dist[row, a]
        support = np.where((np.arange(5) != a[:, None])[:, :, None], dist[:, :5], 0).max(1)
        ct = np.sort(dist[:, 5:], axis=1)[:, ::-1]
        if flip:
            ct = ct[:, :, ::-1]
        # Best site for a carrier backed by one teammate versus two defenders.
        gap = np.minimum(bomb, support) - ct[:, 1]
        site = gap.argmax(1)
        return (
            np.c_[bomb.max(1), bomb.min(1), gap.max(1), ct[row, 0, site], support[row, site], (bomb - ct[:, 0]).max(1)]
            * has[:, None]
        )

    base = np.c_[state, clock / 60, has, route[:, :5].max((1, 2)), route[:, 5:].max((1, 2))]
    print("carried,plants,T loss,plants after T loss", has.sum(), plant.sum(), side.sum(), plant[side].sum())
    if history:
        return d, side, base, plant, route, c4, eligible, ix
    return (
        d,
        side,
        base,
        plant,
        dict(
            line=block(line, carrier),
            route=block(route, carrier),
            swap=block(route, peer),
            flip=block(route, carrier, True),
        ),
    )


def main():
    d, side, base, plant, arms = access()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        for task, y in [("plant", plant), ("win", d.win.to_numpy() == side)]:
            sign = 1 if task == "plant" else (2 * side.astype(float) - 1)[:, None]
            losses = {}
            for model, z in dict(
                base=base, state=base[:, :-4], **{key: np.c_[base, sign * block] for key, block in arms.items()}
            ).items():
                pred = logistic(z[:, None, :], y[:, None], masks)[:, 0]
                loss = (pred - y) ** 2
                losses[model] = loss
                for scope, m in [("all", np.ones(len(s), bool)), ("T_loss", side)]:
                    diff = (loss - losses["base"]) * m
                    boot = np.bincount(s, diff)[draws].sum(1) / np.bincount(s, m.astype(float))[draws].sum(1)
                    rows.append(
                        dict(
                            split=name,
                            task=task,
                            model=model,
                            scope=scope,
                            n=m.sum(),
                            brier=loss[m].mean(),
                            lo=np.quantile(boot, 0.025),
                            hi=np.quantile(boot, 0.975),
                            forecast=pred[m].mean(),
                            observed=y[m].mean(),
                        )
                    )
    table = pd.DataFrame(rows)
    print(table[(table.split == "series") | (table.model == "route")].round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderaccess16_scores.csv", index=False)


if __name__ == "__main__":
    main()
