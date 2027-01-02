"""Opening-tick paired readiness for direction conditional on a decisive next kill."""

import numpy as np
import pandas as pd
from worldrelayopentraderrace16 import OUT, degrees, inputs, logistic


def paired(d, side):
    r = d.index.to_numpy()
    with np.load(OUT / "exactgrid-local.npz") as f:
        ix = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][ix], r)
        x = f["x"][ix, np.flatnonzero(f["offsets"] == 0).item()]
        ids = pd.MultiIndex.from_arrays([f[key][ix] for key in ("r", "tick", "killer", "victim")])
    with np.load(OUT / "riebeckite_local/crocoitefeedray-sight-local.npz") as f:
        pos = pd.MultiIndex.from_arrays([f[c] for c in "rtpw"]).get_indexer(ids)
        assert (pos >= 0).all()
        view = f["view"][pos, np.flatnonzero(f["hs"] == 0).item()]
    is_home = (np.arange(10) < 5) == side[:, None]
    live = x[:, :, 5] > 0
    a = np.where(live & is_home)[1].reshape(len(r), 4, 1)
    b = np.where(live & ~is_home)[1].reshape(len(r), 1, 5)
    assert ((live & is_home).sum(1) == 4).all() and ((live & ~is_home).sum(1) == 5).all()
    i = np.arange(len(r))[:, None, None]
    theta = degrees(x)
    dist = np.linalg.norm(x[i, a, :3] - x[i, b, :3], axis=3)

    def readiness(u, v):
        clear = view[i, u, v] & (x[i, u, 14] < 0.1)
        aim = np.exp(-theta[i, u, v] / 12)
        ready = (x[i, u, 9] == 0) & (x[i, u, 8] > 0)
        return np.stack(
            [
                aim,
                clear,
                aim * clear,
                aim * clear * ready,
                aim * clear * (x[i, u, 7] / 5000),
                aim * clear * (1 - x[i, v, 5] / 100),
            ],
            axis=-1,
        )

    left, right = readiness(a, b), readiness(b, a)
    weight = (
        (0.05 + np.maximum(left[..., 1], right[..., 1]))
        * (0.1 + np.maximum(left[..., 0], right[..., 0]))
        * np.exp(-dist / 1200)
    )
    weight /= weight.sum((1, 2), keepdims=True)

    def pool(delta):
        return (weight[..., None] * delta).sum((1, 2))

    return (left - right).mean((1, 2)), pool(left - right), pool(np.roll(left, 1, axis=1) - np.roll(right, 1, axis=2))


def evaluate(horizon):
    d, side, state, direct, outcome = inputs(horizon)
    uniform, delta, swap = paired(d, side)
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

        event = np.isin(outcome, [1, 2, 3, 4])
        plus = np.isin(outcome, [1, 4])
        train = [(tr & event, te) for tr, te in masks]
        losses = {}
        for model, z in dict(
            state=state,
            pooled=direct,
            uniform=np.c_[state, uniform],
            paired=np.c_[state, delta],
            swap=np.c_[state, swap],
        ).items():
            p = logistic(z[:, None, :], plus[:, None], train)[:, 0]
            loss = (p - plus) ** 2 * event
            losses[model] = loss
            boot = np.bincount(s, loss - losses["state"])[draws].sum(1) / np.bincount(s, event.astype(float))[
                draws
            ].sum(1)
            rows.append(
                dict(
                    ticks=horizon,
                    split=name,
                    model=model,
                    n=event.sum(),
                    brier=loss[event].mean(),
                    lo=np.quantile(boot, 0.025),
                    hi=np.quantile(boot, 0.975),
                    accuracy=((p >= 0.5) == plus)[event].mean(),
                    forecast=p[event].mean(),
                    observed=plus[event].mean(),
                )
            )
        for ref in ["swap", "uniform"]:
            diff = losses["paired"] - losses[ref]
            boot = np.bincount(s, diff)[draws].sum(1) / np.bincount(s, event.astype(float))[draws].sum(1)
            print(horizon, name, ref, np.quantile(boot, [0.025, 0.975]))
    return pd.DataFrame(rows)


def main():
    table = pd.concat([evaluate(h) for h in (64, 192)])
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderpair16_scores.csv", index=False)


if __name__ == "__main__":
    main()
