"""Choose opening alert clocks by pair confidence with nested call calibration."""

import numpy as np
import pandas as pd
from worldrelaychoice16 import OUT, choice, context, first, fit, observations, threshold
from worldrelaycrossing16 import false_cut


def run():
    d, (base, selected, bank), lag, pair, _ = observations(range_grid=True, field=context)
    r = d.key.to_numpy()
    t = d.seconds.to_numpy()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    _, idx, count = np.unique(r, return_inverse=True, return_counts=True)
    w = 1 / count[idx]
    label = d.opening_pair_label.to_numpy()
    y = np.where(lag > 192, 26, np.where((lag < 16) | (label < 0), 25, label))
    original = pair & (lag >= 16) & (lag <= 192)
    assert (original <= (selected == y)).all()
    print(
        "valid, early/tied, quiet, recovered", sum(y < 25), sum(y == 25), sum(y == 26), sum((selected == y) & ~original)
    )
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        records = {}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            ids = np.flatnonzero(tr | te)
            train = tr[ids]
            test = te[ids]
            g = s[ids] % 4
            masks = [(train, test)] + [(train & (g != h), train & (g == h)) for h in np.unique(g[train])]
            assert all(not np.isin(s[ids][a], s[ids][b]).any() for a, b in masks)
            angle = fit(base[ids], original[ids], None, s[ids], masks=masks, sample_weight=w[ids])
            probs = choice(bank["forward"][ids], y[ids], w[ids], masks)[:, :25]
            rank = np.argsort(-probs, axis=1)[:, :2]
            top = probs.max(1)
            shortlist = np.take_along_axis(probs, rank, axis=1).sum(1)
            for model, score, pick in [
                ("angle", angle, selected[ids]),
                ("joint", top, rank[:, 0]),
                ("shortlist", shortlist, rank[:, 0]),
            ]:
                correct = pick == y[ids]
                pair_conf = angle if model == "angle" else top
                for policy, cut in [
                    ("sixth", threshold(r[tr], score[train], 6)),
                    ("false5", false_cut(r[tr], t[tr], score[train], correct[train])),
                ]:
                    learn = first(r[tr], t[tr], score[train], cut)
                    c = first(r[te], t[te], score[test], cut)
                    # Calibration uses only calls from inner out-of-fold predictions.
                    p = pair_conf.clip(1e-6, 1 - 1e-6)
                    features = np.c_[np.ones(len(p)), np.log(p / (1 - p))]
                    mask = train.copy()
                    mask[train] = learn
                    calibrated = fit(features, correct, None, s[ids], masks=[(mask, test)])[test]
                    key = (model, policy)
                    if key not in records:
                        records[key] = np.zeros((len(y), 7))
                    records[key][te] = np.c_[
                        c,
                        correct[test],
                        pair_conf[test],
                        calibrated,
                        (rank[test] == y[te, None]).any(1),
                        pick[test] == selected[te],
                        rank[test, 0] == y[te],
                    ]
        for (model, policy), data in records.items():
            c, correct, raw, cal, two, same, joint = data.T
            c = c.astype(bool)
            hit = c & correct.astype(bool)
            assert c.sum() == len(np.unique(r[c]))
            baseline = records["angle", policy]
            delta = hit.astype(int) - baseline[:, 0] * baseline[:, 1]
            low, high = np.quantile(boot(delta), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=model,
                    policy=policy,
                    calls=c.sum(),
                    possible=sum(c & (y < 25)),
                    hits=hit.sum(),
                    half=sum(hit & (lag >= 32)),
                    lead=np.median(lag[hit]),
                    angle=sum(c & (selected == y)),
                    joint=joint[c].sum(),
                    joint_two=two[c].sum(),
                    expected=raw[c].sum(),
                    adjusted=cal[c].sum(),
                    raw_brier=np.mean((raw[c] - correct[c]) ** 2),
                    adjusted_brier=np.mean((cal[c] - correct[c]) ** 2),
                    false100=100 * sum(c & ~hit) / len(np.unique(r)),
                    gain=delta.sum(),
                    low=low,
                    high=high,
                )
            )
    df = pd.DataFrame(rows)
    old = pd.read_csv(OUT / "worldrelaychoice16_scores.csv")
    prior = df[(df.model == "angle") & (df.policy == "sixth")]
    for a, b in [("calls", "calls"), ("angle", "hits"), ("hits", "joint"), ("top2", "joint_two")]:
        np.testing.assert_array_equal(old[old.model == "forward"][a], prior[b])
    print(df.to_string(index=False))
    df.to_csv(OUT / "worldrelayselect16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
