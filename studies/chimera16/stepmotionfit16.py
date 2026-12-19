"""Compare observed step assignment with count-preserving movement proxies."""

import numpy as np
import pandas as pd
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    base, pre = designs(d, h)
    shared = base["shared"]
    live = h[:, -1, :, 5] > 0
    m = np.load(OUT / "territorycheck-local.npz")["marginal"].astype(float)
    sound = np.load(OUT / "demosound-local.npz")["events"][..., 1, 0]
    step = sound[:, -4:].any(1) & live
    older = sound[:, :4].any(1) & live
    move = np.linalg.norm(np.diff(h[:, -5:, :, :3], axis=1), axis=3)

    def team(a):
        return a.reshape(len(d), 2, 5)

    def total(a):
        return team(a).sum(2)

    def centered(a):
        v = total(m * a) - total(a) * total(m) / total(live)
        return v[:, 0] - v[:, 1]

    def top(a):
        x = team(np.where(live, a, -np.inf))
        above = (x[:, :, :, None] < x[:, :, None, :]).sum(3)
        tied = (x[:, :, :, None] == x[:, :, None, :]).sum(3)
        sel = np.clip((total(step)[:, :, None] - above) / tied, 0, 1) * team(live)
        np.testing.assert_allclose(sel.sum(2), total(step))
        return centered(sel.reshape(len(d), 10))

    obs = centered(step)
    np.testing.assert_allclose(obs, base["step"][:, -1], atol=1e-6)
    alt = centered(np.take_along_axis(step, peer_index(live), 1))
    pace = top(move.sum(1))
    burst = top(move.max(1))
    horizontal = top(np.linalg.norm(np.diff(h[:, -5:, :, :2], axis=1), axis=3).max(1))
    old = centered(older)
    motion = np.c_[pace, burst, centered(move.sum(1) / 480), centered(move.max(1) / 120)]
    variants = dict(
        path=pace,
        burst=burst,
        horizontal=horizontal,
        horizontal_step=np.c_[horizontal, obs],
        residual=obs - horizontal,
        older=old,
        rotated=alt,
        motion=motion,
        motion_step=np.c_[motion, obs],
        motion_old=np.c_[motion, old],
        motion_rotated=np.c_[motion, alt],
    )
    rows = []
    for split in ("teams", "maps"):
        cached = np.load(OUT / f"eventowner-{split}-local.npz")
        pred = {key: cached[key][0] for key in ("shared", "step")}
        for name, add in variants.items():
            x = np.c_[shared, add]
            p = pred[name] = np.zeros(n)
            visits = np.zeros(n, int)
            for _, _, tr, te in folds(d, split == "maps"):
                tr = tr[pre[tr]]
                te = te[pre[te]]
                if not len(te):
                    continue
                assert not np.intersect1d(tr, te).size
                visits[te] += 1
                fit = LogisticRegression(C=0.1, max_iter=400).fit(x[tr], y[tr])
                assert fit.n_iter_.max() < 400
                p[te] = fit.predict_proba(x[te])[:, 1]
            np.testing.assert_array_equal(visits, pre[:n])
        np.savez(OUT / f"stepmotionfit-{split}-local.npz", **pred)
        for ref in ("shared", "motion", "path", "burst", "horizontal", "rotated", "motion_rotated"):
            for name, p in pred.items():
                gain = (pred[ref] - y[:n]) ** 2 - (p - y[:n]) ** 2
                assert not gain[~pre[:n]].any()
                by = pd.Series(w * gain).groupby(dev.series.to_numpy()).sum()
                keep = ~dev.series.isin(by.nlargest(2).index).to_numpy()
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        reference=ref,
                        omit_two=np.average(gain[keep], weights=w[keep]),
                        **interval(dev, w, gain),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stepmotionfit.csv", index=False)
    print(
        out[(out.reference == "shared") | ((out.model == "motion_step") & (out.reference == "motion"))]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
