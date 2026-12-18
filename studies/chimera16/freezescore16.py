"""Test freeze-end balance and observed weapon mix as incremental preplant features."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from routeeconomy16 import features
from sklearn.linear_model import LogisticRegression


def composition(z):
    def teams(a):
        return a.reshape(len(z), 2, 5).mean(2)

    def spread(a):
        return a.reshape(len(z), 2, 5).std(2)

    gear = z[:, :, 2] / 5000
    money = z[:, :, 3] / 5000
    items = z[:, :, 6:]
    buy = np.c_[teams(gear), spread(gear), teams(z[:, :, 1] / 100), teams(z[:, :, 4]), teams(z[:, :, 5])[:, 1]]
    weapons = np.c_[teams(items[:, :, 6]), teams(items[:, :, 7:10].any(2)), teams(items[:, :, 1:6].sum(2) / 4)]
    reserve = np.c_[teams(money), spread(money), teams(money >= 0.8)]
    return buy, weapons, reserve


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    base, pre = features(d, h)
    state = base["clock_linear"]
    early = np.load(OUT / "freezebuy-local.npy")
    pistol = d["round"].isin([1, 13]).to_numpy()
    x = h[:, -1]
    live = x[:, :, 5] > 0
    count = live.reshape(len(d), 2, 5).sum(2)
    gear = (x[:, :, 7] * live).reshape(len(d), 2, 5).sum(2) / count
    equal = count[:, 0] == count[:, 1]
    phase = np.c_[equal & (gear.min(1) < 1500), equal & (gear.min(1) >= 4000), count[:, 0] > count[:, 1]]
    models = dict(state=state, pistol=np.c_[state, pistol], phase=np.c_[state, phase], both=np.c_[state, phase, pistol])
    controls = dict(pistol="state", phase="state", both="state")
    for k, key in enumerate(["freeze", "later"]):
        buy, weapon, cash = composition(early[:, k])
        models[key] = np.c_[models["both"], buy]
        models[key + "_weapons"] = np.c_[models[key], weapon]
        models[key + "_cash"] = np.c_[models[key + "_weapons"], cash]
        controls[key] = "both"
        controls[key + "_weapons"] = key
        controls[key + "_cash"] = key + "_weapons"
    rows = []
    for split in ("teams", "maps"):
        patch = np.load(OUT / f"phasepatch-{split}-local.npz")
        ref = patch["clock"]
        raw = {k: np.zeros(n) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            tr = tr[pre[tr]]
            te = te[pre[te]]
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            for k, z in models.items():
                fit = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr])
                raw[k][te] = fit.predict_proba(z[te])[:, 1]
        for key, ctrl in list(controls.items()) + [("freeze_cash", "state"), ("later_cash", "state")]:
            q = np.clip(ref + 0.5 * (raw[key] - raw[ctrl]), 0, 1)
            assert np.isfinite(q).all()
            np.testing.assert_array_equal(ref[~pre[:n]], q[~pre[:n]])
            loss = (q - y[:n]) ** 2
            gain = (ref - y[:n]) ** 2 - loss
            rows.append(
                dict(
                    split=split,
                    model=key,
                    control=ctrl,
                    brier=w @ loss,
                    ece=score(q, y[:n], w)["ece"],
                    pistol_contribution=w @ (gain * pistol[:n]),
                    vs_patch=w @ ((patch["combined"] - y[:n]) ** 2 - loss),
                    **interval(dev, w, gain),
                )
            )
        np.savez(OUT / f"freezescore-{split}-local.npz", **raw)
    pd.DataFrame(rows).to_csv(OUT / "freezescore.csv", index=False)


if __name__ == "__main__":
    main()
