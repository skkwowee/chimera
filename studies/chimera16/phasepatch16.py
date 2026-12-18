"""After inspecting development errors, compare small fixed side and phase offsets."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from routeeconomy16 import features
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = d.win.to_numpy()
    models, pre = features(d, h)
    x = h[:n, -1]
    live = x[:, :, 5] > 0
    count = live.reshape(n, 2, 5).sum(2)
    gear = (x[:, :, 7] * live).reshape(n, 2, 5).sum(2) / count
    delta = count[:, 0] - count[:, 1]
    rich = (delta == 0) & (gear.min(1) >= 4000)
    poor = (delta == 0) & (gear.min(1) < 1500)
    lead = delta > 0
    correction = rich.astype(float) - poor + lead
    other = rich.astype(float) - poor + (delta < 0)
    first = dev.seconds.eq(dev.groupby(["series", "demo", "round"]).seconds.transform("min")).to_numpy()
    fw = weights(dev[first])
    rows = []
    for split in ("teams", "maps"):
        mix = np.load(OUT / f"territorymix-{split}-local.npz")
        ref = np.where(pre[:n], mix["pressure_player"], mix["pressure"])
        keys = ["base", "clock_linear"]
        designs = {k: models[k] for k in keys}
        designs["clock_wrong"] = np.c_[models["base"], models["clock_shift"][:, -10::2]]
        raw = {k: np.zeros(n) for k in designs}
        for _, _, tr, te in folds(d, split == "maps"):
            tr = tr[pre[tr]]
            te = te[pre[te]]
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            for k, z in designs.items():
                raw[k][te] = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        timed = np.clip(ref + 0.5 * (raw["clock_linear"] - raw["base"]), 0, 1)
        shuffled = np.clip(ref + 0.5 * (raw["clock_wrong"] - raw["base"]), 0, 1)

        def move(q, v):
            use = pre[:n] & (v != 0)
            return np.where(use, expit(logit(q.clip(1e-7, 1 - 1e-7)) + 0.1 * v), q)

        p = dict(
            ref=ref,
            clock=timed,
            clock_wrong=shuffled,
            constant=move(ref, np.ones(n)),
            lead=move(ref, lead),
            poor=move(ref, -poor.astype(float)),
            rich=move(ref, rich),
            buy=move(ref, rich.astype(float) - poor),
            offset=move(ref, correction),
            opposite=move(ref, other),
            combined=move(timed, correction),
        )
        for k, q in p.items():
            assert np.isfinite(q).all()
            np.testing.assert_array_equal(q[~pre[:n]], ref[~pre[:n]])
            loss = (q - y[:n]) ** 2
            gain = (ref - y[:n]) ** 2 - loss
            omit = [np.average(gain, weights=w * dev["map"].ne(name)) for name in dev["map"].unique()]
            ll = -np.log(np.where(y[:n], q, 1 - q).clip(1e-7, 1))
            rows.append(
                dict(
                    split=split,
                    model=k,
                    brier=w @ loss,
                    logloss=w @ ll,
                    ece=score(q, y[:n], w)["ece"],
                    first_gain=fw @ gain[first],
                    omit_min=min(omit),
                    vs_incumbent=w @ ((mix["incumbent"] - y[:n]) ** 2 - loss),
                    **interval(dev, w, gain),
                )
            )
        np.savez(OUT / f"phasepatch-{split}-local.npz", **p)
    pd.DataFrame(rows).to_csv(OUT / "phasepatch.csv", index=False)


if __name__ == "__main__":
    main()
