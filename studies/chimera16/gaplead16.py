"""Offline spectator experiment on the quiet projected pairs of gaplanes16.

The target is the named pair's first firearm damage in either direction
64-192 ticks after cutoff. Earlier hits count separately. Train directly or
multiply a stored out-of-fold 0-3 s forecast by the estimated conditional
chance that damage waits at least 1 s. Path gate also sees joint projected
motion of the two players. The balanced ranking gives one point for a hit
in three seconds and one more for at least a second of warning, then divides
by two. No future events enter eligibility or inputs.

Fixed cutoffs are chronological. Matched-volume cutoffs use retrospective
quantiles of held-out round peak scores without labels, for comparison only.
In either case call the highest score on the first qualifying snapshot,
once per round. Bootstrap by series with scores and cutoffs held fixed.
"""

import numpy as np
import pandas as pd
from gaplanes16 import calls, inputs
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler


def fit(x, y, train, check):
    sc = StandardScaler()
    model = LogisticRegression(C=0.1, max_iter=200, tol=1e-5)
    model.fit(sc.fit_transform(x[train]), y[train])
    assert model.n_iter_.max() < 200
    return model.predict_proba(sc.transform(x[check]))[:, 1]


def joint(x, r, i, j):
    # Both eyes and targets move. Transpose the return ray's route axes to
    # keep each hypothetical T and CT action paired before taking the union.
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    a = grid[r, 5 * i + j - 5, 0]
    b = grid[r, 5 * j + i, 0].swapaxes(-1, -2)
    union = a | b
    return np.c_[x, union[:, :, 1, 1], union.mean((2, 3)), union[:, :, 1:, 1:].any((2, 3))]


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, blocks, masks = inputs(d, h)
    x = blocks["forward"]
    del blocks
    live = h[:, -1, :, 5] > 0
    row, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    np.testing.assert_array_equal(row, r)
    j += 5
    test = r < n
    use = masks["quiet_forward"] & test
    assert use.sum() == 2534
    keys = ["series", "demo", "round"]
    rd = d.groupby(keys).ngroup().to_numpy()
    total = np.unique(rd[:n]).size
    rd, time = rd[r[use]], d.seconds.to_numpy()[r[use]]
    group = pd.factorize(d.series.iloc[r[use]])[0]
    groups = group.max() + 1
    boot = np.random.default_rng(16).multinomial(groups, np.ones(groups) / groups, size=5000)

    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    g = np.c_[gun[r, i, j, 0], gun[r, j, i, 0]]
    tick = np.where(g > 0, g, 999).min(1)
    hit = tick <= 192
    target = hit & (tick >= 64)
    # Compute extra paths only where the conditional fit or forecast needs them.
    subset = np.flatnonzero(hit | use)
    paths = joint(x[subset], r[subset], i[subset], j[subset])
    first = np.full(len(d), 999)
    np.minimum.at(first, r, tick)
    shots = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r[use]]
    first_shot = np.where(shots > 0, shots, 999).min(1)
    other_first = first[r[use]] < tick[use]
    timely, any_hit, lead = target[use], hit[use], tick[use]
    output = []

    for split in ("teams", "maps"):
        with np.load(OUT / f"gaplanes-{split}-local.npz") as cache:
            for key, v in dict(r=r, i=i, j=j, quiet_forward=masks["quiet_forward"]).items():
                np.testing.assert_array_equal(v[test], cache[key])
            base = cache["forward"][cache["quiet_forward"]]
        scores = {key: np.full(use.sum(), np.nan) for key in ("direct", "gate", "path_gate")}
        for _, name, tr, te in folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train, check = np.isin(r, tr), use & np.isin(r, te)
            idx = check[use]
            if not idx.any():
                continue
            assert np.isnan(scores["direct"][idx]).all()
            scores["direct"][idx] = fit(x, target, train, check)
            scores["gate"][idx] = base[idx] * fit(x, target, train & hit, check)
            conditional = fit(paths, target[subset], (train & hit)[subset], check[subset])
            scores["path_gate"][idx] = base[idx] * conditional
        assert all(np.isfinite(v).all() for v in scores.values())
        scores = {"any3": base, **scores}
        scores["balanced"] = (base + scores["gate"]) / 2
        ref = {t: calls(rd, time, base, np.ones(len(rd), bool), t) for t in (0.3, 0.5, 0.7)}
        if split == "maps":
            assert len(ref[0.5]) == 332 and timely[ref[0.5]].sum() == 97
        for model, p in scores.items():
            peak = np.full(rd.max() + 1, -1.0)
            np.maximum.at(peak, rd, p)
            ordered = np.sort(peak)
            cuts = [
                ("matched", t, t if model == "any3" else ordered[-len(idx) - 1 : -len(idx) + 1].mean())
                for t, idx in ref.items()
            ]
            if model == "balanced":
                cuts += [("fixed", None, t) for t in (0.3, 0.4, 0.5, 0.6)]
            elif model != "any3":
                cuts += [("fixed", None, t) for t in (0.2, 0.25, 0.3, 0.35, 0.4)]
            for mode, ref_level, level in cuts:
                idx = calls(rd, time, p, np.ones(len(rd), bool), level)
                if not len(idx):
                    continue
                comparison = {}
                if mode == "matched":
                    original = ref[ref_level]
                    assert len(original) == len(idx) == np.unique(rd[idx]).size
                    if model == "any3":
                        np.testing.assert_array_equal(idx, original)

                    def totals(rows):
                        return np.bincount(group[rows], timely[rows], minlength=groups)

                    diff = totals(idx) - totals(original)
                    low, high = np.quantile(boot @ diff, [0.025, 0.975])
                    comparison = dict(gain=diff.sum(), low=low, high=high, improved=(diff > 0).sum())
                ok = idx[timely[idx]]
                soon = idx[any_hit[idx]]
                output.append(
                    dict(
                        split=split,
                        model=model,
                        mode=mode,
                        ref_level=ref_level,
                        level=level,
                        rounds=total,
                        eligible=np.unique(rd).size,
                        pairs=len(rd),
                        events=timely.sum(),
                        ap=average_precision_score(timely, p),
                        brier=np.mean((p - timely) ** 2) if model not in ("any3", "balanced") else np.nan,
                        calls=len(idx),
                        coverage=len(idx) / total,
                        timely=len(ok),
                        too_late=len(soon) - len(ok),
                        missed=len(idx) - len(soon),
                        precision=len(ok) / len(idx),
                        any_precision=len(soon) / len(idx),
                        lead_s=np.median(lead[soon]) / 64 if len(soon) else np.nan,
                        timely_other_first=other_first[ok].sum(),
                        timely_no_early_shot=(first_shot[ok] >= 64).sum(),
                        **comparison,
                    )
                )
    table = pd.DataFrame(output)
    table.to_csv(OUT / "gaplead.csv", index=False)
    print(table[table["mode"] == "matched"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
