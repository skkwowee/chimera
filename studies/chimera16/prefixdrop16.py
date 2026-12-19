"""Refit feature subsets before computing early-weight adjustments, development only."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from prefixfit16 import rules
from routeeconomy16 import features
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    designs, pre = features(d, h)
    z = designs["clock_linear"]
    b = designs["base"].shape[1]
    j = b - 14
    assert j == 46 + 2 * (z.shape[1] - b)
    acts = np.r_[15:43, j + 2 : j + 4]
    state = np.r_[0:15, 43:46, j + 6 : b]
    variants = dict(
        full=np.arange(z.shape[1]),
        no_steps=np.delete(np.arange(z.shape[1]), j + 3),
        no_shots=np.delete(np.arange(z.shape[1]), j + 2),
        no_spot_aim_hit=np.delete(np.arange(z.shape[1]), np.r_[19:39]),
        no_events=np.delete(np.arange(z.shape[1]), np.r_[j + 2 : j + 4]),
        no_pairs=np.delete(np.arange(z.shape[1]), np.r_[15:43]),
        no_activity=np.delete(np.arange(z.shape[1]), acts),
        state=state,
        state_activity=np.r_[state, acts],
    )
    rows = []
    for split in ("teams", "maps"):
        patch = np.load(OUT / f"phasepatch-{split}-local.npz")
        gear = np.load(OUT / f"freezescore-{split}-local.npz")
        ref = np.clip(patch["combined"] + 0.5 * (gear["freeze_weapons"] - gear["both"]), 0, 1)
        prefix = np.load(OUT / f"prefixfit-{split}-local.npz")
        old = np.load(OUT / f"clockweights-{split}-local.npz")
        pred = {"full": np.stack([old["window"][1], prefix["flat"], prefix["decay"]])}
        for name, cols in variants.items():
            if name == "full":
                continue
            x = np.ascontiguousarray(z[:, cols])
            p = pred[name] = np.zeros((3, n))
            visits = np.zeros(n, int)
            for _, _, tr, te in folds(d, split == "maps"):
                tr = tr[pre[tr]]
                te = te[pre[te]]
                if not len(te):
                    continue
                assert not np.intersect1d(tr, te).size
                visits[te] += 1
                sw = dict(rules(d.iloc[tr]))
                for i, sample in enumerate((None, sw["flat"], sw["decay"])):
                    fit = LogisticRegression(C=0.1, max_iter=400).fit(x[tr], y[tr], sample_weight=sample)
                    assert fit.n_iter_.max() < 400
                    p[i, te] = fit.predict_proba(x[te])[:, 1]
            np.testing.assert_array_equal(visits, pre[:n])
        np.savez(OUT / f"prefixdrop-{split}-local.npz", **pred)
        for i, method in enumerate(("window", "flat", "decay")):
            for mode in ("raw", "adjust"):
                models = {
                    k: np.where(pre[:n], v[i], ref) if mode == "raw" else np.clip(ref + 0.5 * (v[i] - v[0]), 0, 1)
                    for k, v in pred.items()
                }
                for name, p in models.items():
                    loss = (y[:n] - p) ** 2
                    gain = (models["full"] - y[:n]) ** 2 - loss
                    by = pd.Series(gain * w).groupby(dev["map"].to_numpy()).sum()
                    keep = ~dev["map"].isin(by.nlargest(2).index).to_numpy()
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            fit=method,
                            variant=name,
                            brier=w @ loss,
                            ece=score(p, y[:n], w)["ece"],
                            vs_ref=w @ ((ref - y[:n]) ** 2 - loss),
                            omit_maps=np.average(gain[keep], weights=w[keep]),
                            **interval(dev, w, gain),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "prefixdrop.csv", index=False)
    print(
        out[out.fit == "decay"][["split", "mode", "variant", "brier", "vs_ref", "gain", "lower", "upper"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
