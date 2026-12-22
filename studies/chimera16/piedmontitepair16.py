"""Four-outcome calibration of Piedmontite's strongest current sightline.

Follow-up to a development diagnostic, not confirmation. Select the
highest active score above .5 among living opposing pairs at injury.
Break ties by row-major Salal order. Source means the player looking
towards the target, not necessarily who inflicted the original wound.
Both are alive at the pause. Count any deaths by +128 ticks or earlier
round end, not necessarily kills by the selected opponent. Pressure,
exposure and firearm readiness use both teams' spectator telemetry.

Joint sums Viburnumstart held mass. Magnitude refits the probabilities
of no loss and both dying given any loss on each legal training fold,
using only impact features. Preserve the Joint conditional direction
among single deaths. Direct learns that direction independently. No
forecast is a training feature. No adjustment to the 1,024-case model
or the round-win head. Lower summed four-class Brier is better. Gap
means predicted minus observed rate. Series bootstrap treats forecasts
as fixed. First uses one earliest eligible clock per round. Strict
holds out teams, event and map. Clean also blocks shared players.
Teams allows common maps. Maps may overlap series. Anonymous series
ordinals index the sorted development series with eligible pauses.
"""

import numpy as np
import pandas as pd
import piedmontitevalue16 as value


def select(z):
    t = z["t"]
    x = t["pos"][:, :, 3]
    g = t["geom"][:, 3]
    live = t["live"]
    team = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (team[:, None] != team)
    loaded = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    weight = (0.65 * g[:, :, :, 6] + 0.35 * g[:, :, :, 7]) * loaded[:, :, None] * valid
    r = np.flatnonzero(weight.max((1, 2)) > 0.5)
    i, j = np.divmod(weight[r].reshape(len(r), 100).argmax(1), 10)
    assert valid[r, i, j].all()
    assert len(r) == 7625
    y = z["loss"][r, i] + 2 * z["loss"][r, j]
    np.testing.assert_array_equal(y, (t["dt"][r, i] <= 128).astype(int) + 2 * (t["dt"][r, j] <= 128))

    def view(a, b):
        return np.c_[
            x[r, a, 5:11],
            x[r, a, 14],
            t["roles"][r, a, :2],
            t["signal"][r, a, 2:4, :4].reshape(len(r), -1),
            g[r, a, b],
            t["geom"][r, 1, a, b, 6],
            weight[r, a].sum(1),
            weight[r, :, a].sum(1),
            weight[r, :, a].max(1),
        ]

    features = np.c_[z["count"][r], t["context"][r], i < 5, view(i, j), view(j, i)]
    return r, i, j, y.astype(int), features


def predict(z, s, r, i, j, y, features):
    law, _ = value.load(z["t"], s, "joint")
    a, b = (law[r] @ value.BITS)[np.arange(len(r))[:, None], np.stack([i, j], 1)].T
    single = (law[r] @ value.FLAG)[np.arange(len(r)), 10 * i + j]
    both = a - single
    joint = np.c_[1 - a - b + both, single, b - both, both]
    assert joint.min() > -1e-6
    joint = joint.clip(0, 1)
    joint /= joint.sum(1, keepdims=True)
    train, test = value.splits(z["d"], z["t"], s)
    p = np.zeros((len(y), 3))
    assert (test[:, r].sum(0) == 1).all()
    for u, v in zip(train[:, r], test[:, r], strict=True):
        assert not np.any(u & v)
        m = value.intercept(value.design(features, u))
        for k, (eligible, label) in enumerate([(y >= 0, y == 0), (y > 0, y == 3), ((y == 1) | (y == 2), y == 1)]):
            rows = u & eligible
            w = value.fit(m[rows], label[rows].astype(float), 130)
            p[v, k] = value.expit(m[v] @ w)
    p0 = p[:, 0]
    p3 = (1 - p0) * p[:, 1]
    one = (1 - p0) * (1 - p[:, 1])
    odds = joint[:, 1] / (joint[:, 1] + joint[:, 2]).clip(1e-12)

    def mix(direction):
        return np.c_[p0, one * direction, one * (1 - direction), p3]

    return dict(joint=joint, magnitude=mix(odds), direct=mix(p[:, 2]))


def main():
    assert value.CACHE.exists()
    z = value.setup()
    r, i, j, y, features = select(z)
    idx = np.arange(len(r))
    each = value.first(z["r"][r], z["t"]["clock"][r], -idx)
    series, _ = pd.factorize(z["d"].series.to_numpy()[z["r"][r]], sort=True)
    truth = np.eye(4)[y]
    rows = []
    for split in ("strict", "clean", "teams", "maps"):
        bank = predict(z, split, r, i, j, y, features)
        for scope, k in dict(all=idx, first=each).items():
            sid = series[k]
            n = np.bincount(sid)
            take = n > 0
            size = n[take]
            group = np.eye(len(n))[sid].T[take]
            boot = np.random.default_rng(1607).multinomial(len(size), np.ones(len(size)) / len(size), 2000)

            def record(name, p, group=group, size=size, k=k, boot=boot, scope=scope, split=split, bank=bank):
                hit = truth[k]
                pred = p[k]
                loss = ((hit - pred) ** 2).sum(1)
                diff = ((hit - bank["joint"][k]) ** 2).sum(1) - loss
                gaps = pred - hit
                amount = group @ np.c_[gaps, diff]
                samples = boot @ amount / (boot @ size)[:, None]
                lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
                row = dict(
                    split=split,
                    scope=scope,
                    model=name,
                    n=len(k),
                    series=len(size),
                    rounds=np.unique(z["r"][r[k]]).size,
                    min_n=size.min(),
                    median_n=np.median(size),
                    max_n=size.max(),
                    brier=loss.mean(),
                    gain=diff.mean(),
                    low=lo[-1],
                    high=hi[-1],
                )
                for code, tag in enumerate(("neither", "source_only", "target_only", "both")):
                    row.update(
                        {
                            tag + "_obs": hit[:, code].mean(),
                            tag + "_pred": pred[:, code].mean(),
                            tag + "_gap": gaps[:, code].mean(),
                            tag + "_lo": lo[code],
                            tag + "_hi": hi[code],
                            tag + "_above": (amount[:, code] > 0).sum(),
                            tag + "_macro": (amount[:, code] / size).mean(),
                        }
                    )
                rows.append(row)
                if scope == "all":
                    print(
                        split,
                        name,
                        len(k),
                        len(size),
                        size.min(),
                        np.median(size),
                        size.max(),
                        row["neither_above"],
                        row["neither_obs"],
                        row["neither_pred"],
                        row["brier"],
                        row["gain"],
                        row["low"],
                        row["high"],
                        flush=True,
                    )

            for name, p in bank.items():
                record(name, p)
            if split == "strict" and scope == "all":
                for h in np.flatnonzero(take):
                    sel = k[sid == h]
                    rows.append(
                        dict(
                            split=split,
                            scope="series",
                            model="joint",
                            ordinal=h,
                            n=len(sel),
                            rounds=np.unique(z["r"][r[sel]]).size,
                            neither_n=(y[sel] == 0).sum(),
                            neither_obs=(y[sel] == 0).mean(),
                            neither_pred=bank["joint"][sel, 0].mean(),
                            neither_gap=(bank["joint"][sel, 0] - (y[sel] == 0)).mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(value.OUT / "piedmontitepair.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
