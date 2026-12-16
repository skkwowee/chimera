"""Compare fresh geometry to stale geometry under the same clock and fitted weights."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def main():
    from features14 import development, make_blocks

    dev, _, _ = load_forecasts()
    d, h, r, _ = development()
    n = len(dev)
    keys = ["series", "demo", "round", "seconds"]
    prev = d.set_index(keys).index.get_indexer(d.assign(seconds=d.seconds - 5).set_index(keys).index)
    j = np.flatnonzero(prev[:n] >= 0)
    i = prev[j]
    np.testing.assert_array_equal(h[i, -1], h[j, 6])
    np.testing.assert_array_equal(d.fold.to_numpy()[i], d.fold.to_numpy()[j])
    hp = h[j, 6:, :, 5]
    flags = np.load(DEST / "observed_local.npy", mmap_mode="r")[j, 6:, :, 0]
    quiet = (hp == hp[:, :1]).all((1, 2)) & ~flags.any((1, 2)) & (h[j, 6:, 0, 13] == h[j, 6:7, 0, 13]).all(1)
    live = (hp[:, -1] > 0).all(1)
    b = make_blocks(d, h, r)
    # Exclude health and roster deltas from the motion block.
    motion = b["motion"].reshape(len(d), 3, 37)[:, :, np.r_[0:14, 21:35]].reshape(len(d), -1)
    fixed = np.c_[b["phase"], b["economy"], h[:, -1, 0, 13], np.load(DEST / "clock_local.npy")[:, 0]]
    x = np.c_[fixed, b["route"], motion].astype(float)
    target = d.win.to_numpy()
    ten = (h[:, -1, :, 5] > 0).all(1)
    rows = []
    for split in ("teams", "maps"):
        pred = np.full((n, 10), np.nan)
        for fold in range(8):
            tr, te = partition(d, fold)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr if name is None else tr[~same[tr]]
                test = te if name is None else te[same[te]]
                test = test[prev[test] >= 0]
                assert not np.isin(prev[test], train).any()
                wt = round_weights(d.iloc[train])
                mu, sd = x[train].mean(0), x[train].std(0).clip(min=1e-4)
                z = ((x[train] - mu) / sd).clip(-6, 6)
                fit = LogisticRegression(C=0.005, max_iter=400).fit(z, target[train], sample_weight=wt / wt.mean())
                # Retrain on paired rows, giving the stale model the same current clock at training time.
                pairs = train[prev[train] >= 0]
                assert np.isin(prev[pairs], train).all()
                weights_pair = round_weights(d.iloc[pairs])
                for k, source in enumerate((None, prev, np.arange(len(d))), 4):

                    def design(ix, source=source):
                        return (
                            fixed[ix]
                            if source is None
                            else np.c_[fixed[ix], b["route"][source[ix]], motion[source[ix]]]
                        )

                    v = design(pairs)
                    center, scale = v.mean(0), v.std(0).clip(min=1e-4)
                    paired = LogisticRegression(C=0.005, max_iter=400).fit(
                        ((v - center) / scale).clip(-6, 6),
                        target[pairs],
                        sample_weight=weights_pair / weights_pair.mean(),
                    )
                    pred[test, k] = paired.predict_proba(((design(test) - center) / scale).clip(-6, 6))[:, 1]
                    for status in (True, False):
                        group = pairs[ten[pairs] == status]
                        evaluate = test[ten[test] == status]
                        if not len(evaluate):
                            continue
                        wt_group = round_weights(d.iloc[group])
                        u = design(group)
                        center, scale = u.mean(0), u.std(0).clip(min=1e-4)
                        model = LogisticRegression(C=0.005, max_iter=400).fit(
                            ((u - center) / scale).clip(-6, 6), target[group], sample_weight=wt_group / wt_group.mean()
                        )
                        pred[evaluate, k + 3] = model.predict_proba(((design(evaluate) - center) / scale).clip(-6, 6))[
                            :, 1
                        ]
                for k, (route, movement) in enumerate(((False, False), (True, False), (False, True), (True, True))):
                    v = np.c_[
                        fixed[test], b["route"][test if route else prev[test]], motion[test if movement else prev[test]]
                    ]
                    pred[test, k] = fit.predict_proba(((v - mu) / sd).clip(-6, 6))[:, 1]
        assert np.isfinite(pred[j]).all()
        for group, mask in (("quiet", quiet), ("ten", quiet & live), ("reduced", quiet & ~live)):
            ix = j[mask]
            frame = dev.iloc[ix]
            w = weights(frame)
            losses = (pred[ix] - target[ix, None]) ** 2
            for ref, k, recipe in (
                (0, 1, "route"),
                (0, 2, "motion"),
                (0, 3, "both"),
                (4, 6, "paired_vs_state"),
                (5, 6, "paired_vs_stale"),
                (7, 9, "separate_vs_state"),
                (8, 9, "separate_vs_stale"),
                (6, 9, "separate_vs_pooled"),
            ):
                diff = losses[:, ref] - losses[:, k]
                by = pd.Series(w * diff).groupby(frame["map"].to_numpy()).sum()
                rows.append(
                    dict(
                        split=split,
                        group=group,
                        recipe=recipe,
                        n=len(ix),
                        maps=(by > 0).sum(),
                        reference=w @ losses[:, ref],
                        brier=w @ losses[:, k],
                        **interval(frame, w, diff),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "quietspace.csv", index=False)


if __name__ == "__main__":
    main()
