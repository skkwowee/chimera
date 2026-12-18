"""Can a defender avoid all attackers at once on a single projected path?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression
from splitdanger16 import design


def features(ix):
    data = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    past = np.load(OUT / "pastview-local.npz")
    clear = ~past["smoke"][ix, -1, :5, 5:] & (past["flash"][ix, -1, :5, None] <= 0)
    visible = past["possible"][ix, -1, :5, 5:]

    def pressure(direction):
        # Maximize over each attacker's path. Keep common CT path and horizon.
        z = data[ix, :25, direction, :2].reshape(-1, 5, 5, 2, 4, 4)
        m = z.any(4) & clear[..., None, None]
        possible = m.any((3, 4)) | visible
        counts = m.sum(1)
        worst = counts.max(2)
        best = worst.min(2)
        marginal = np.stack([possible.sum(1), visible.sum(1), m.mean((3, 4)).sum(1), m.mean((3, 4)).max(1)], 2)
        joint = np.stack(
            [best, worst.max(2), (worst == 0).mean(2), (worst >= 2).mean(2), worst[:, :, 1], worst[:, :, 0]], 2
        )
        assert (joint[:, :, 1] <= marginal[:, :, 0]).all()
        return marginal, joint

    m, j = pressure(0)
    rev, k = pressure(1)
    return dict(grid=m, joint=np.dstack([m, j]), reverse=np.dstack([rev, k]))


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, live, _, sole, j, quiet, fields = design(d, h)
    extra = features(ix)
    ticks = np.load(OUT / "outcomes-local.npz")["when"][ix, 5:]
    death = (ticks > 0) & (ticks <= 192)
    test = np.flatnonzero(sole & (ix < len(dev)))
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        old = np.load(OUT / f"splitdanger-{split}-local.npz")
        np.testing.assert_array_equal(old["ix"], ix[test])
        swing = old["value"][:, 1] - old["value"][:, 0]
        pred = {k: old[k] for k in ("first", "forward", "base")}
        for key, z in extra.items():
            x = np.dstack([fields["forward"], z])
            p = np.full(len(test), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                a, i = np.where(np.isin(ix, tr)[:, None] & live)
                b = np.flatnonzero(np.isin(ix[test], te))
                if not len(b):
                    continue
                reg = LogisticRegression(C=0.15, max_iter=400).fit(x[a, i], death[a, i])
                p[b] = reg.predict_proba(x[test[b], j[test[b]]])[:, 1]
            assert np.isfinite(p).all()
            pred[key] = p
        np.savez(OUT / f"splitpaths-{split}-local.npz", **pred)
        for key in pred:
            if key == "joint":
                continue
            for task in ("death", "quiet", "win"):
                if task == "win":
                    f = dev
                    t = dev.win.to_numpy()
                    u = ref
                    v = ref.copy()
                    v[ix[test]] = (u[ix[test]] + 0.5 * (pred["joint"] - pred[key]) * swing).clip(0, 1)
                else:
                    mask = quiet[test, j[test]] if task == "quiet" else np.ones(len(test), bool)
                    f = dev.iloc[ix[test[mask]]]
                    t = death[test, j[test]][mask].astype(float)
                    u, v = pred[key][mask], pred["joint"][mask]
                w = weights(f)
                a, b = (u - t) ** 2, (v - t) ** 2
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=key,
                        n=len(w),
                        baseline=w @ a,
                        brier=w @ b,
                        ece=score(v, t, w)["ece"],
                        **interval(f, w, a - b),
                    )
                )
        pd.DataFrame(rows).to_csv(OUT / "splitpaths.csv", index=False)


if __name__ == "__main__":
    main()
