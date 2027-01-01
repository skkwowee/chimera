"""Opening damage race, lethal returns and killer-side round wins. Development only."""

import numpy as np
import pandas as pd
from worldrelayactor16 import OUT, damage, design, features, inputs
from worldrelaytrace16 import history
from worldrelaytrade16 import train


def data(observations=None):
    d, x, m, clear, angle = inputs() if observations is None else observations
    n = len(d)
    t = np.arange(n)
    slots = np.where(m)[1].reshape(n, 4)
    current = features(d, x, slots, clear, angle)
    feat, _, _ = history(d, x, slots, current)
    z, masks = design(d, x, m, clear, angle)
    base = z[:, 0, masks[4].astype(bool)][:, 1:]
    own = (x[:, :, 5] > 0) & ~m

    def resources(team):
        return np.c_[
            (team * x[:, :, 5]).sum(1) / 500, (team * x[:, :, 7]).sum(1) / 25000, (team * x[:, :, 6]).sum(1) / 500
        ]

    # Select the strongest current threat without outcomes or future movement.
    score = current[:, :, 6] + current[:, :, 7] + 0.25 * current[:, :, 0] + 0.25 * current[:, :, 1]
    best = score.argmax(1)
    state = np.c_[base, resources(own), resources(m), d.age.to_numpy() / 100, current[t, best, 9:]]
    real = feat[t, best, 14:25]
    swapped = feat[t, best, 25:]
    print("changed", np.any(np.abs(real - swapped) > 1e-6, axis=1).sum())
    assert np.isfinite(state).all()
    give, take = damage(d)
    code = np.select([give < take, (take < give) & (d.label == "trade"), take < give], [1, 3, 2], 0)
    assert sum(code > 0) == 247
    print("classes", np.bincount(code))
    return d, state, real, swapped, code, np.minimum(give, take)


def run():
    d, state, real, wrong, code, lead = data()
    n = len(d)
    y = d.win.to_numpy()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.map(lambda name: sorted(name.rsplit("-", 2)[0].split("-vs-")))
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    denom = boot(np.ones(n))

    def interval(v):
        return np.quantile(boot(v) / denom, [0.025, 0.975])

    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", teams.map("|".join).to_numpy())]:
        splits = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                held = set(teams[te].explode())
                tr &= teams.map(held.isdisjoint).to_numpy()
                assert held.isdisjoint(teams[tr].explode())
            assert not np.isin(s[tr], s[te]).any()
            splits.append((tr, te))
        for name, h in [("current", np.zeros_like(real)), ("actual", real), ("swapped", wrong)]:
            pred = np.full((3, n, 5), np.nan)
            for start in range(0, len(splits), 6):
                folds = splits[start : start + 6]
                avg = np.mean(
                    [
                        train(np.c_[state, h], code, y, np.ones(n), folds, seed)
                        for seed in [1601, 1602, 1603, 1604, 1605]
                    ],
                    axis=0,
                )
                for i, (_, test) in enumerate(folds):
                    pred[:, test] = avg[:, i, test]
            np.testing.assert_allclose(pred[:, :, 1:].sum(2), 1, atol=1e-6)
            win = (pred[:, :, 0] - y) ** 2
            for j, head in enumerate(["direct", "auxiliary", "linked"]):
                prob = pred[j, :, 1:]
                loss = ((prob - np.eye(4)[code]) ** 2).sum(1)
                if name == "current" and j == 1:
                    ref = loss
                lo, hi = interval(win[j] - win[0])
                alo, ahi = interval(win[j] - win[1])
                row = dict(
                    split=split,
                    history=name,
                    head=head,
                    n=n,
                    win=win[j].mean(),
                    vs_direct=(win[j] - win[0]).mean(),
                    low=lo,
                    high=hi,
                    vs_aux=(win[j] - win[1]).mean(),
                    aux_low=alo,
                    aux_high=ahi,
                )
                if j:
                    a, b = interval(loss - ref)
                    directional = np.c_[prob[:, 1], prob[:, 2:].sum(1)]
                    call = directional.max(1) >= 0.25
                    right = call & (code > 0) & (directional.argmax(1) == (code >= 2))
                    row.update(
                        race=loss.mean(),
                        delta=(loss - ref).mean(),
                        race_low=a,
                        race_high=b,
                        calls=sum(call),
                        expected=directional[call].max(1).sum(),
                        hits=sum(right),
                        late=sum(right & (lead >= 16)),
                        false20=20 * sum(call & ~right) / n,
                        lead=np.median(lead[right]),
                    )
                rows.append(row)
            print(split, name, win.mean(1), flush=True)
    out = pd.DataFrame(rows)
    print(out[out.split == "series"].to_string(index=False))
    out.to_csv(OUT / "worldrelayimpact16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
