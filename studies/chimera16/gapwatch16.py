"""Two-player spectator watch lists for fixed development warnings.

Grade the unique next discharge through tick 192 regardless of damage.
A tie or silence is a miss. Lead is to that shot. Paired differences
use all calls, resampling series. No direction label is used in selection.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, load_forecasts


def two(p):
    return np.argsort(-p, axis=1, kind="stable")[:, :2]


def separate(p):
    return np.c_[p[:, :5].argmax(1), 5 + p[:, 5:].argmax(1)]


def main():
    d = load_forecasts()[0]
    h = development()[1]
    fire = np.load(OUT / "nextfire-local.npy")
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaplatent-{split}-local.npz")
        r = z["r"]
        assert r.max() < len(d)
        x = h[r, -1]
        live = x[:, :, 5] > 0
        side = np.arange(10) // 5
        pair = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
        dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
        nearest = np.where(pair, dist, np.inf).reshape(len(r), -1).argmin(1)
        align = np.where(pair, np.exp(-degrees(x) / 15 - dist / 800), 0).max(2)
        choices = dict(nearest=np.c_[nearest // 10, nearest % 10], aligned=two(align), aligned_side=separate(align))
        for name in ("pair", "shooter", "mixed", "later"):
            p = z[name].sum(2)
            choices[name] = two(p)
            choices[name + "_side"] = separate(p)
        shot = np.where(fire[r] > 0, fire[r], 193)
        first = shot.min(1)
        unique = (first <= 192) & ((shot == first[:, None]).sum(1) == 1)
        assert unique.sum() == 358
        actual = shot.argmin(1)
        g = pd.factorize(d.series.iloc[r])[0]
        n = g.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        denom = w @ np.bincount(g)
        correct = {}
        for name, picks in choices.items():
            assert (picks[:, 0] != picks[:, 1]).all() and live[np.arange(len(r))[:, None], picks].all()
            correct[name] = unique & (actual[:, None] == picks).any(1)
        for name, hit in correct.items():
            pick = choices[name]
            row = dict(
                split=split,
                model=name,
                calls=len(r),
                unique=unique.sum(),
                hits=hit.sum(),
                timely_unique=(unique & (first >= 32)).sum(),
                timely=(hit & (first >= 32)).sum(),
                lead_s=np.median(first[hit]) / 64,
                rate=hit.mean(),
                conditional=hit.sum() / unique.sum(),
                same_side=(pick[:, 0] // 5 == pick[:, 1] // 5).sum(),
            )
            for ctrl in ("nearest", "aligned", "aligned_side", "pair", "later_side"):
                delta = hit.astype(int) - correct[ctrl]
                draw = w @ np.bincount(g, delta) / denom
                row[ctrl + "_gain"] = delta.mean()
                row[ctrl + "_lo"], row[ctrl + "_hi"] = np.quantile(draw, [0.025, 0.975])
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapwatch.csv", index=False)
    print(out.iloc[:, :8].to_string(index=False))
    print(out.query("model=='later'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
