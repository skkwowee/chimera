"""Development winner tests for reach, backup, traffic weighting and recent gains."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = d.win.to_numpy()
    z = np.load(OUT / "territory-local.npy")
    phase = h[:, -1, 0, 13]
    live = h[:, -1, :, 5] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]

    def diff(v):
        return v[:, :5].sum(1).astype(float) - v[:, 5:].sum(1)

    parity = diff(live) == 0
    base = np.c_[context(d, h)[1], diff(inv[:, :, 6]), diff(inv[:, :, 6:10].any(2)), parity]
    models = {"state": base}
    fixed = {}
    for name, route, zone in [("line", 0, 0), ("path", 1, 0), ("central", 1, 1), ("shift", 1, 2)]:
        u = z[:, :, route, zone]
        v = u[:, :, 0] - u[:, :, 1]
        net = v[:, -1]
        models[name] = np.c_[base, net, net * phase[:, None]]
        fixed[name] = net[:, 0]
        if name == "path":
            models["area"] = np.c_[base, net[:, 0], net[:, 0] * phase]
            for k, a in [("gain", v[:, 2] - v[:, 1]), ("lead", v[:, 1] - v[:, 0])]:
                models[k] = np.c_[models[name], a * 4]
                fixed[k] = a[:, 0] * 4
        if name in ("central", "shift"):
            models[name + "_extra"] = np.c_[models["path"], net]
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"conversion-{split}-local.npz")
        ref = data["current_awp"]
        raw = {k: np.full(n, np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            for k, x in models.items():
                raw[k][te] = LogisticRegression(C=0.1, max_iter=400).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
        changes = {
            k: ("path" if k in ["gain", "lead", "central_extra", "shift_extra"] else "state")
            for k in models
            if k != "state"
        }
        changes.update(path_vs_line="line", path_vs_area="area")
        tests = {
            key: (a, np.clip(ref + 0.5 * (raw[key.split("_vs_")[0]] - raw[a]), 0, 1)) for key, a in changes.items()
        }
        for key, x in fixed.items():
            tests["fixed_" + key] = ("ref", expit(logit(ref.clip(1e-7, 1 - 1e-7)) + 0.25 * x[:n]))
        for k, (a, p) in tests.items():
            assert np.isfinite(p).all()
            loss = (p - y[:n]) ** 2
            gain = (ref - y[:n]) ** 2 - loss
            rows.append(
                dict(
                    split=split,
                    model=k,
                    base=a,
                    brier=w @ loss,
                    ece=score(p, y[:n], w)["ece"],
                    vs_incumbent=w @ ((data["ref"] - y[:n]) ** 2 - loss),
                    pre=w @ (gain * (phase[:n] == 0)),
                    post=w @ (gain * (phase[:n] > 0)),
                    **interval(dev, w, gain),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "territoryscore.csv", index=False)


if __name__ == "__main__":
    main()
