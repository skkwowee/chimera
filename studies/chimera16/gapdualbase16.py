"""Frozen warnings, one opposing pair selected before outcome inspection.

Any opposing firearm damage between these two within 192 ticks qualifies.
Also grade strict first pair, exchange both ways and time to pair damage.
Paired uncertainty resamples series, retaining misses in the denominator.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, load_forecasts


def main():
    d = load_forecasts()[0]
    h = development()[1]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaplatent-{split}-local.npz")
        r = z["r"]
        assert r.max() < len(d)
        x = h[r, -1]
        live = x[:, :, 5] > 0
        valid = live[:, :5, None] & live[:, None, 5:]
        dist = np.linalg.norm(x[:, :5, None, :3] - x[:, None, 5:, :3], axis=3)
        aim = np.exp(-degrees(x) / 15)
        a, b = aim[:, :5, 5:], aim[:, 5:, :5].transpose(0, 2, 1)
        near = np.exp(-dist / 800)
        scores = dict(nearest=near, best=near * np.maximum(a, b), summed=near * (a + b))
        for key in ("pair", "shooter", "mixed", "later"):
            p = z[key]
            scores[key] = p[:, :5, 5:] + p[:, 5:, :5].transpose(0, 2, 1)
        t = gun[r, :, :, 0]
        t = np.where((t > 0) & (t <= 192), t, 193)
        earliest = t.min((1, 2))
        edges = np.minimum(t[:, :5, 5:], t[:, 5:, :5].transpose(0, 2, 1))
        assert not ((edges <= 192) & ~valid).any()
        unique = ((edges == earliest[:, None, None]).sum((1, 2)) == 1) & (earliest <= 192)
        g = pd.factorize(d.series.iloc[r])[0]
        n = g.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        denom = w @ np.bincount(g)
        outcomes = {}
        for model, score in scores.items():
            pair = np.where(valid, score, -np.inf).reshape(len(r), -1).argmax(1)
            i, j = pair // 5, pair % 5 + 5
            u = np.arange(len(r))
            one, two = t[u, i, j], t[u, j, i]
            lag = np.minimum(one, two)
            win = lag <= 192
            outcomes[model] = dict(
                any_hit=win,
                both=(one <= 192) & (two <= 192),
                first=unique & (lag == earliest),
                timely=win & (lag >= 32),
                one_second=win & (lag >= 64),
            )
            for metric, hit in outcomes[model].items():
                row = dict(
                    split=split,
                    model=model,
                    metric=metric,
                    calls=len(r),
                    damage_calls=(earliest <= 192).sum(),
                    hits=hit.sum(),
                    rate=hit.mean(),
                    lead_s=np.median(lag[hit]) / 64 if hit.any() else np.nan,
                )
                for ctrl in ("nearest", "best", "summed"):
                    if ctrl not in outcomes:
                        continue
                    diff = hit.astype(int) - outcomes[ctrl][metric]
                    draw = w @ np.bincount(g, diff) / denom
                    row[ctrl + "_gain"] = diff.mean()
                    row[ctrl + "_lo"], row[ctrl + "_hi"] = np.quantile(draw, [0.025, 0.975])
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapdualbase.csv", index=False)
    print(
        out.query("model in ['nearest','best','summed','later'] and metric in ['any_hit','both','timely']")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
