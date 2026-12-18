"""How much do step radius and firearm source add to changing geometry?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import Ridge
from uncovered16 import build


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    t = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:, :, :, 0]
    y = ((t > 0) & (t <= 128)).any(2).astype(float)
    rows = []
    loss = {}
    balance = {}
    summary = []
    for mode in [
        "silent",
        "gun",
        "step",
        "both",
        "wrong",
        "static_both",
        "static_silent",
        "static_wrong",
        "static_gun",
    ]:
        live, m = build(h, mode)
        z = m["coverage"]
        for split in ("teams", "maps"):
            p = np.full((n, 10), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                if not len(te):
                    continue
                reg = Ridge(alpha=50).fit(z[tr][live[tr]], y[tr][live[tr]])
                p[te] = reg.predict(z[te].reshape(-1, z.shape[-1])).reshape(-1, 10).clip(0, 1)
            assert np.isfinite(p).all()
            mse = (((p - y[:n]) ** 2) * live[:n]).sum(1) / live[:n].sum(1)
            loss[split, mode] = mse
            net = p * live[:n]
            balance[split, mode] = net[:, :5].sum(1) - net[:, 5:].sum(1)
            if mode == "both":
                ref = pd.read_csv(OUT / "uncovered.csv")
                np.testing.assert_allclose(
                    w @ mse,
                    ref.loc[(ref.split == split) & (ref.task == "player") & (ref.model == "coverage"), "brier"].item(),
                    atol=1e-8,
                )
    for split in ("teams", "maps"):
        for a, b in [
            ("silent", "gun"),
            ("silent", "step"),
            ("silent", "both"),
            ("gun", "both"),
            ("wrong", "both"),
            ("static_both", "both"),
            ("static_silent", "static_both"),
            ("static_wrong", "static_both"),
            ("static_gun", "static_both"),
        ]:
            ref = np.load(OUT / f"conversion-{split}-local.npz")["current_awp"]
            win = dev.win.to_numpy()
            pred = np.clip(ref + 0.25 * (balance[split, b] - balance[split, a]), 0, 1)
            summary.append(
                dict(
                    split=split,
                    baseline=a,
                    model=b,
                    brier=w @ (pred - win) ** 2,
                    ece=score(pred, win, w)["ece"],
                    **interval(dev, w, (ref - win) ** 2 - (pred - win) ** 2),
                )
            )
            rows.append(
                dict(
                    split=split,
                    baseline=a,
                    model=b,
                    base=w @ loss[split, a],
                    brier=w @ loss[split, b],
                    **interval(dev, w, loss[split, a] - loss[split, b]),
                )
            )
    pd.DataFrame(summary).to_csv(OUT / "coveragewin.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "coveragecue.csv", index=False)


if __name__ == "__main__":
    main()
