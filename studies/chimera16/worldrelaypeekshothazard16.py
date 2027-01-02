"""Forecast death 16–32 ticks ahead by survival or conditional timing."""

import numpy as np
import pandas as pd
from worldrelaypeekshotcross16 import OUT, cohort, logistic


def main():
    d, designs, event, any_death, lag, *_ = cohort()
    y = any_death & (lag >= 16)
    assert y.sum() == 1697
    state = designs["base"]
    pressure = designs["pressure"]
    alive = np.c_[state, pressure[:, -1]]
    features = dict(alive=alive, pressure=pressure)
    print("eligible", len(np.unique(event[y])))
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    assert (teams.str.len() == 2).all()
    pair = teams.map(lambda v: "|".join(sorted(v))).to_numpy()
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        early = any_death & ~y
        assert np.all(np.sum([te for _, te in masks], axis=0) == 1)
        for design, z in features.items():

            def fit(target, risk=None, masks=masks, z=z):
                folds = masks if risk is None else [(tr & risk, te) for tr, te in masks]
                return logistic(z[:, None, :], target[:, None], folds)[:, 0]

            direct = fit(y)
            staged = (1 - fit(early)) * fit(y, ~early)
            timing = fit(any_death) * fit(y, any_death)
            for model, p in dict(direct=direct, staged=staged, timing=timing).items():
                loss = (p - y) ** 2
                diff = loss - (direct - y) ** 2
                boot = np.bincount(s, diff)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                top = np.argsort(-p)[:100]
                good = top[y[top]]
                unique = len(np.unique(event[good]))
                rows.append(
                    dict(
                        split=name,
                        design=design,
                        model=model,
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        forecast=p[top].mean(),
                        correct=len(good),
                        unique=unique,
                        late=early[top].sum(),
                        no_death=(~any_death[top]).sum(),
                        coverage=unique / len(np.unique(event[y])),
                        median_ms=np.median(lag[good]) * 1000 / 64,
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshothazard16_scores.csv", index=False)


if __name__ == "__main__":
    main()
