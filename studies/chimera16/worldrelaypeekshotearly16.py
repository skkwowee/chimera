"""Compare direct 250–500 ms forecasts with any-time risk at the same alert budget."""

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
    features = dict(base=state, alive=alive, pressure=pressure, anytime=pressure)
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
        immediate = {}
        for model, z in features.items():
            if model == "anytime":
                continue
            p = logistic(z[:, None, :], any_death[:, None], masks)[:, 0]
            immediate[model] = (p - any_death) ** 2
        diff = immediate["pressure"] - immediate["alive"]
        boot = np.bincount(s, diff, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[draws].sum(1)
        print(name, {k: v.mean() for k, v in immediate.items()}, np.quantile(boot, [0.025, 0.975]))
        losses = {}
        for model, z in features.items():
            target = any_death if model == "anytime" else y
            p = logistic(z[:, None, :], target[:, None], masks)[:, 0]
            loss = (p - y) ** 2
            losses[model] = loss
            top = np.argsort(-p)[:100]
            good = top[y[top]]
            unique = len(np.unique(event[good]))
            for ref in ["alive"] if model == "pressure" else ["base"]:
                boot = np.bincount(s, loss - losses[ref], minlength=size)[draws].sum(1) / np.bincount(
                    s, minlength=size
                )[draws].sum(1)
                rows.append(
                    dict(
                        split=name,
                        model=model,
                        ref=ref,
                        brier=loss.mean() if model != "anytime" else None,
                        too_late=(any_death[top] & ~y[top]).sum(),
                        no_death=(~any_death[top]).sum(),
                        lo=np.quantile(boot, 0.025) if model != "anytime" else None,
                        hi=np.quantile(boot, 0.975) if model != "anytime" else None,
                        forecast=p[top].mean(),
                        correct=len(good),
                        unique=unique,
                        false_or_duplicate=100 - unique,
                        coverage=unique / len(np.unique(event[y])),
                        median_ms=np.median(lag[good]) * 1000 / 64,
                        unique_250ms=len(np.unique(event[good[lag[good] >= 16]])),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotearly16_scores.csv", index=False)


if __name__ == "__main__":
    main()
