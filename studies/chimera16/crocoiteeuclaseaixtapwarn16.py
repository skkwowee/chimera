"""Train on timely releases and compare equal-sized retrospective replay lists."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapentry16 import OUT, compare, folds, grid, main
from crocoiteeuclaseaixtaporient16 import angle


def run(b, d, source, o, models):
    r = o["r"]
    j = np.arange(len(r))
    u = o["j"]
    x = o["x"]
    active = o["active"][:, 32:]
    start = active[:, 1:65].any(1)
    delay = 1 + active[:, 1:65].argmax(1)
    trace = active[j[:, None], delay[:, None] + np.arange(64)]
    short = start & ~trace.all(1)
    stop = delay + (~trace).argmax(1)

    def attack(t):
        step = np.linalg.norm(x[:, t, :5, 2:5] - x[:, t - 16, :5, 2:5], axis=2)
        return (step * (x[:, t, :5, 0] > 0)).max(1) / 64

    base = np.c_[models["current"], attack(32)]
    rows = []
    flags = []
    for lag in [0, 4, 8]:
        t = 32 + lag
        a = x[j, t, u]
        nearby = x[:, 33 : t + 1, 5:]
        tapped = ((nearby[:, :, :, 0] > 0) & (nearby[:, :, :, 1] > 0)).any((1, 2))
        eligible = o["valid"][:, t] & ~tapped & (a[:, 0] > 0) & (x[:, t, :5, 0] > 0).any(1)
        assert (delay[eligible & start] > lag).all()
        vec = o["bomb"] - a[:, 2:5]
        dist = np.linalg.norm(vec, axis=1)
        vec[:, 2] -= 64 - 18 * a[:, 7]
        aim = angle(a, vec / np.linalg.norm(vec, axis=1).clip(1)[:, None])
        prior = np.linalg.norm(o["bomb"] - x[j, t - 8, u, 2:5], axis=1)
        motion = np.c_[dist / 100, (prior - dist) / 32, aim / 90, a[:, 7]]
        assert eligible.all()
        z = base if lag == 0 else np.c_[base, motion, attack(t)]
        series, group = np.unique(d.series.to_numpy()[r], return_inverse=True)
        draws = np.random.default_rng(879).multinomial(len(series), np.full(len(series), 1 / len(series)), size=2500)[
            :, group
        ]
        quota = np.maximum(1, np.rint(draws.sum(1) * 25 / len(r))).astype(int)

        def precision(p, y, draws=draws, quota=quota):
            order = np.argsort(-p, kind="stable")
            weights = draws[:, order]
            count = np.minimum(weights, np.maximum(0, quota[:, None] - weights.cumsum(1) + weights))
            assert np.array_equal(count.sum(1), quota)
            return (count @ y[order]) / quota

        for k, tr, te in folds(b, source):
            assert not tr[te, j].any()
            weights = tr / np.bincount(r)[r]
            pen = np.full((len(tr), z.shape[1] + 1), 15.0)
            pen[:, :10] = 5

            def fit(y, z=z, pen=pen, te=te, weights=weights):
                return grid(z, y * 0.998 + 0.001, weights, pen)[te, j]

            raw = fit(short)
            for minimum in [16, 32]:
                timely = short & (stop >= minimum + lag)
                direct = fit(timely)
                rate = (weights @ timely / weights.sum(1))[te]
                scaled = raw * ((weights @ timely) / (weights @ short))[te]
                path = raw * fit(timely, weights=weights * short)
                loss = {
                    name: ((p - timely) ** 2)[:, None]
                    for name, p in dict(raw=raw, direct=direct, rate=rate, path=path, scaled=scaled).items()
                }
                compare(
                    rows,
                    d,
                    r,
                    r >= 0,
                    lag,
                    "entry",
                    k[:-1],
                    loss,
                    [("direct", "raw"), ("direct", "rate"), ("direct", "scaled"), ("path", "scaled"), ("path", "rate")],
                    [f"timely{minimum}"],
                )
                ref = precision(raw, timely)
                for name, p in [("raw", raw), ("direct", direct), ("path", path)]:
                    ix = np.argsort(-p, kind="stable")[:25]
                    hits = ix[timely[ix]]
                    lo, hi = np.quantile(precision(p, timely) - ref, [0.025, 0.975])
                    med = np.median(stop[hits] - lag) if len(hits) else np.nan
                    flags.append(
                        [
                            lag,
                            k[:-1],
                            minimum,
                            name,
                            len(r),
                            timely.sum(),
                            len(ix),
                            len(hits),
                            short[ix].sum() - len(hits),
                            (~short[ix]).sum(),
                            med,
                            p[ix].mean(),
                            timely[ix].mean(),
                            lo,
                            hi,
                        ]
                    )
    cols = "lag split minimum model n possible flags timely late false median score observed low high"
    pd.DataFrame(flags, columns=cols.split()).to_csv(
        OUT / "crocoiteeuclaseaixtapwarnflags.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapwarn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(run)
