"""Estimate an objective-zone log odds adjustment using only the training side of each fold."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from plantvalue16 import features
from reliability16 import score
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    z = np.load(OUT / "zones-local.npy", mmap_mode="r").any(2).astype(float)
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    x, own, live = features(d, h, r)
    eligible = c.any(1) & (live[:, :5].sum(1) > 1) & (h[:, -1, 0, 13] == 0)
    flag = z[:, -1].astype(bool) & eligible
    y = d.win.to_numpy(dtype=float)
    profiles = dict(team=x, carrier=np.column_stack([x, own[np.arange(len(d)), c.argmax(1)]]))
    rows = []
    for split in ("teams", "maps"):
        inc = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"].astype(float)
        old = np.load(OUT / f"plantvalue-{split}-local.npz")
        _, real, _, avg, contrast = old["pred"].T
        prior = inc.copy()
        prior[old["ix"]] = np.clip(prior[old["ix"]] + (real - avg) * contrast, 0, 1)
        preds = dict(plant=prior)
        for name, context in profiles.items():
            delta = np.full(n, np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                a = tr[eligible[tr]]
                design = np.column_stack([StandardScaler().fit_transform(context[a]), z[a, -1]])
                model = LogisticRegression(C=0.1, max_iter=500).fit(design, y[a])
                delta[te] = model.coef_[0, -1]
            assert np.isfinite(delta).all()
            p = inc.copy()
            f = flag[:n]
            p[f] = expit(logit(inc[f]) + delta[f])
            preds[name] = p
        for sample, frame in dict(all=dev, flag=dev[flag[:n]]).items():
            ix = frame.index.to_numpy()
            w = weights(frame)
            for name, p in preds.items():
                for control, q in [("incumbent", inc), ("plant", prior)]:
                    if name == control:
                        continue
                    oldloss = (q[ix] - y[ix]) ** 2
                    rows.append(
                        dict(
                            split=split,
                            sample=sample,
                            recipe=name,
                            control=control,
                            n=len(ix),
                            reference=w @ oldloss,
                            **score(p[ix], y[ix], w),
                            **interval(frame, w, oldloss - (p[ix] - y[ix]) ** 2),
                        )
                    )
        np.savez(OUT / f"zoneodds-{split}-local.npz", **preds)
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    t.to_csv(OUT / "zoneodds.csv", index=False)
    print(
        t[["split", "sample", "recipe", "control", "brier", "gain", "lower", "upper", "improved", "ece"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
