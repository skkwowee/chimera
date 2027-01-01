"""Competing opening damage hazards from one frozen spectator clock."""

import numpy as np
import pandas as pd
from worldrelaycrossing16 import OUT, false_cut, first, fit, observations, threshold


def forecast(x, s, w, lag, pair, masks, targets):
    def model(label, risk):
        return fit(x, label, None, s, masks=[(tr & risk, te) for tr, te in masks], sample_weight=w)

    survival = np.ones(len(s))
    same = []
    other = []
    for a, b in [(1, 15), (16, 64), (65, 128), (129, 192)]:
        at_risk = lag >= a
        event = at_risk & (lag <= b)
        hazard = model(event, at_risk)
        identity = model(pair, event)
        same.append(survival * hazard * identity)
        other.append(survival * hazard * (1 - identity))
        survival *= 1 - hazard
    np.testing.assert_allclose(sum(same) + sum(other) + survival, 1)
    direct = np.stack([model(y, np.ones(len(s), bool)) for y in targets])
    return np.stack([direct, [same[1], same[2] + same[3], sum(same[1:]), sum(other), survival]])


def run():
    d, bank, lag, pair, _ = observations(range_grid=True)
    r = d.key.to_numpy()
    t = d.seconds.to_numpy()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    keys, index, count = np.unique(r, return_inverse=True, return_counts=True)
    weights = 1 / count[index]
    short = pair & (lag >= 16) & (lag <= 64)
    delayed = pair & (lag > 64) & (lag <= 192)
    targets = [short, delayed, short | delayed, ~pair & (lag <= 192), lag > 192]
    assert np.all((pair & (lag < 16)).astype(int) + sum(y.astype(int) for y in targets[2:]) == 1)
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        preds = np.full((2, 5, len(s)), np.nan)
        calls = np.zeros((2, 2, 5, len(s)), bool)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            ids = np.flatnonzero(tr | te)
            train = tr[ids]
            test = te[ids]
            inner = s[ids] % 4
            masks = [(train, test)] + [(train & (inner != g), train & (inner == g)) for g in np.unique(inner[train])]
            out = forecast(
                bank["forward"][ids], s[ids], weights[ids], lag[ids], pair[ids], masks, [y[ids] for y in targets]
            )
            preds[:, :, te] = out[:, :, test]
            for m in range(2):
                for j, y in enumerate(targets[:3]):
                    p = out[m, j, train]
                    for h, cut in enumerate([threshold(r[tr], p, 6), false_cut(r[tr], t[tr], p, y[tr])]):
                        calls[h, m, j, te] = first(r[te], t[te], preds[m, j, te], cut)
        assert np.isfinite(preds).all()
        for j, (task, y) in enumerate(zip(["short", "delayed", "wide", "other", "quiet"], targets, strict=True)):
            for m, name in enumerate(["direct", "hazard"]):
                p = preds[m, j]
                loss = (p - y) ** 2
                delta = loss - (preds[0, j] - y) ** 2
                lo, hi = np.quantile(boot(weights * delta) / boot(weights), [0.025, 0.975])
                for h, policy in enumerate(["sixth", "false5"] if j < 3 else ["score"]):
                    c = calls[h, m, j]
                    hit = c & y
                    assert c.sum() == len(np.unique(r[c]))
                    low, high = np.quantile(boot(hit.astype(int) - (calls[h, 0, j] & y)), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            model=name,
                            policy=policy,
                            brier=np.average(loss, weights=weights),
                            delta=np.average(delta, weights=weights),
                            lo=lo,
                            hi=hi,
                            calls=c.sum(),
                            expected=p[c].sum(),
                            hits=hit.sum(),
                            low=low,
                            high=high,
                            half=sum(hit & (lag >= 32)),
                            lead=np.median(lag[hit]) if hit.any() else np.nan,
                            false100=100 * sum(c & ~y) / len(keys),
                        )
                    )
    df = pd.DataFrame(rows)
    old = pd.read_csv(OUT / "worldrelaydelayed16_scores.csv")
    for j, task in enumerate(["short", "delayed", "wide"]):
        ref = old[
            (old.model == "forward")
            & (old.divisor != 21)
            & (old.start == [16, 65, 16][j])
            & (old.end == [64, 192, 192][j])
        ]
        for col in ["calls", "expected", "hits", "brier"]:
            np.testing.assert_allclose(df[(df.model == "direct") & (df.task == task)][col], ref[col], atol=1e-7)
    print(df[(df.split == "series") | ((df.model == "hazard") & (df.policy == "sixth"))].to_string(index=False))
    df.to_csv(OUT / "worldrelayhazard16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
