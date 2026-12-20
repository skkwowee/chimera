"""Two distinct opposing pairs on fixed development calls.

Linked means one common roster slot. Actual links count any two firearm
damage pairs sharing a player within 3 s, without order or causality.
Lead is to earliest successful predicted pair. Timely shot additionally
requires at least 32 ticks before any firearm discharge.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    fire = np.load(OUT / "nextfire-local.npy")
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gapdual-{split}-local.npz")
        r = np.load(OUT / f"gaplatent-{split}-local.npz")["r"]
        use = np.searchsorted(z["r"], r)
        np.testing.assert_array_equal(z["r"][use], r)
        assert r.max() < len(d)
        scores = np.full((len(z["r"]), 25), -np.inf)
        scores[z["e"], 5 * z["i"] + z["j"] - 5] = z["forward"]
        p = scores[use]
        order = np.argsort(-p, axis=1, kind="stable")
        x, y = np.triu_indices(25, 1)
        linked = (x // 5 == y // 5) | (x % 5 == y % 5)
        include = (x == order[:, :1]) | (y == order[:, :1])
        total = p[:, x] + p[:, y]
        options = dict(free=True, linked_top=linked & include, linked_sum=linked, separate_top=~linked & include)
        shot = np.where(fire[r] > 0, fire[r], 193).min(1)
        t = gun[r, :, :, 0]
        t = np.where((t > 0) & (t <= 192), t, 193)
        lag = np.minimum(t[:, :5, 5:], t[:, 5:, :5].transpose(0, 2, 1)).reshape(len(r), 25)
        assert np.isfinite(p[lag <= 192]).all()
        success = lag <= 192
        links = success[:, x] & success[:, y] & linked
        actual = links.any(1)
        g = pd.factorize(d.series.iloc[r])[0]
        n = g.max() + 1
        boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        den = boot @ np.bincount(g)
        base = {}
        for name, m in options.items():
            best = np.where(m, total, -np.inf).argmax(1)
            a, b = x[best], y[best]
            ix = np.arange(len(r))
            assert np.isfinite(total[ix, best]).all()
            early = np.minimum(lag[ix, a], lag[ix, b])
            late = np.maximum(lag[ix, a], lag[ix, b])
            either = early <= 192
            both = late <= 192
            exact = both & linked[best]
            row = dict(
                split=split,
                model=name,
                calls=len(r),
                pred_link=linked[best].sum(),
                actual_two=(success.sum(1) >= 2).sum(),
                actual_link=actual.sum(),
                actual_link_sets=links.sum(),
                either=either.sum(),
                both=both.sum(),
                exact_link=exact.sum(),
                link_recall=exact.sum() / actual.sum(),
                link_either=(actual & either).sum(),
                at_least_half=(either & (early >= 32)).sum(),
                timely_shot=(either & (shot >= 32)).sum(),
                median_lead=np.median(early[either]) / 64,
                median_second=np.median(late[both]) / 64,
            )
            for key, val in dict(either=either, both=both, exact=exact).items():
                diff = val.astype(int) - base.setdefault(key, val)
                draw = boot @ np.bincount(g, diff) / den
                row[key + "_gain"] = diff.mean()
                row[key + "_lo"], row[key + "_hi"] = np.quantile(draw, [0.025, 0.975])
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaplinked.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
