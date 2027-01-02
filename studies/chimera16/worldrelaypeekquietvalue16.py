"""Cross-fit silent-helper damage forecasts inside each downstream training fold."""

import numpy as np
import pandas as pd
from worldrelaypeekjointfocus16 import logistic
from worldrelaypeekquietaim16 import OUT, choice, prepare


def main():
    d, s, teams, pair, maps, base, models, allowed, y, trade, state, *_ = prepare()
    n = len(d)
    quiet = allowed[:, :4]
    hit = y < 4
    win = d.win.to_numpy(copy=True)
    assert n == 1673 and hit.sum() == 130
    rows = []
    counts = []
    for h in (False, True):
        for t in (False, True):
            m = (hit == h) & (trade == t)
            counts.append(dict(hit=h, trade=t, rounds=m.sum(), opening_team_wins=win[m].sum()))
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, maps[f] if name == "map" else s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        results = {}
        for model in ["frozen", "current"]:
            one = base[0]
            raw = np.stack(base + models[model], 2)
            direct = np.c_[state, (raw * quiet[:, :, None]).max(1), (raw * quiet[:, :, None]).sum(1)]
            z = np.pad(np.stack(base + models[model] + [one * 0, one * 0], 2), ((0, 0), (0, 1), (0, 0)))
            z[:, 4, -2] = 1
            pred = np.zeros((n, 5))
            stacked = {key: np.zeros(n) for key in ["trade", "win"]}
            for tr, te in masks:
                inner = [(tr & (s % 3 != j), tr & (s % 3 == j)) for j in range(3)]
                # Fill excluded rows with outer predictions. Only tr and te enter downstream fitting/scoring.
                p = choice(z, y, np.ones(n), inner + [(tr, ~tr)], allowed=allowed)
                pred[te] = p[te]
                if model == "current":
                    aug = np.c_[direct, 1 - p[:, 4], p[:, :4].max(1)]
                    for key, target in [("trade", trade), ("win", win)]:
                        stacked[key][te] = logistic(aug[:, None, :], target[:, None], [(tr, ~tr), (tr, tr)])[te, 0]
            event = pred[:, :4].sum(1)
            ident = pred[hit, y[hit]] / event[hit]
            results[model] = {"occurrence": (event - hit) ** 2, "identity_nll": np.zeros(n)}
            results[model]["identity_nll"][hit] = -np.log(ident.clip(min=1e-15))
            for key, target in [("trade", trade), ("win", win)]:
                direct_p = logistic(direct[:, None, :], target[:, None], masks)[:, 0]
                results[model][key] = (direct_p - target) ** 2
            if model == "current":
                results["stacked"] = {
                    key: (stacked[key] - target) ** 2 for key, target in [("trade", trade), ("win", win)]
                }
        for model, values in results.items():
            ref = "current" if model == "stacked" else "frozen"
            for key, loss in values.items():
                mask = hit if key == "identity_nll" else np.ones(n, bool)
                delta = np.bincount(s, loss - results[ref][key], minlength=size)[draws].sum(1) / np.bincount(
                    s, mask, minlength=size
                )[draws].sum(1)
                rows.append(
                    dict(
                        split=name,
                        model=model,
                        reference=ref,
                        target=key,
                        loss=loss[mask].mean(),
                        lo=np.quantile(delta, 0.025),
                        hi=np.quantile(delta, 0.975),
                    )
                )
    for suffix, items in [("counts", counts), ("scores", rows)]:
        table = pd.DataFrame(items)
        table.to_csv(OUT / f"worldrelaypeekquietvalue16_{suffix}.csv", index=False)
        print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
