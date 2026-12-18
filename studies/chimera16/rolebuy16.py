"""Earliest recorded weapon ownership crossed with current behavior on development rounds.

Earliest is the first history frame at the earliest forecast in each round.
Only live teammates exchange roles. Own steps and shots are activity markers.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from routeeconomy16 import features
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def design(d, h):
    x, pre = features(d, h)
    live = h[:, -1, :, 5] > 0
    first = d.groupby(["series", "demo", "round"]).seconds.transform("idxmin").to_numpy()
    ages = d.seconds.to_numpy()[first] - 8
    assert (ages >= 0).all() and (ages <= d.seconds.to_numpy() - 8).all()
    assert not (live & (h[first, 0, :, 5] <= 0)).any()
    peer = peer_index(live)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")

    def role(a):
        return np.stack([a[:, :, 6] > 0, a[:, :, 7:10].any(2)], 2).astype(float) * live[:, :, None]

    early = role(inv[first, 0])
    now = role(inv[:, -1])
    m = np.load(OUT / "territorycheck-local.npz")["marginal"]
    shots = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    step = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1, 0].any(1)
    acts = np.dstack([m, shots, step]) * live[:, :, None]
    counts = live.reshape(len(d), 2, 5).sum(2)

    def team(z):
        return z.reshape(len(d), 2, 5, -1).sum(2)

    base = np.c_[
        x["clock_linear"],
        team(early).reshape(len(d), -1),
        team(now).reshape(len(d), -1),
        team(acts).reshape(len(d), -1),
    ]
    models = {"base": base}
    for label, r in [("early", early), ("current", now)]:
        centered = r - np.repeat(team(r) / counts[:, :, None].clip(min=1), 5, axis=1)
        for name, w in [("actual", centered), ("rotate", np.take_along_axis(centered, peer[:, :, None], axis=1))]:
            np.testing.assert_allclose(team(w * live[:, :, None]), 0, atol=1e-8)
            pair = team(w[:, :, :, None] * acts[:, :, None, :]).reshape(len(d), 2, 2, 3)
            v = pair[:, 0] - pair[:, 1]
            for key, sl in [("control", [0]), ("fire", [1]), ("step", [2]), ("all", [0, 1, 2])]:
                if label == "current" and key != "all":
                    continue
                models[label + "_" + key + "_" + name] = np.c_[base, v[:, :, sl].reshape(len(d), -1)]
    changes = (early != now).any(2) & live
    print("earliest seconds", np.unique(ages, return_counts=True), "changes", changes.sum(), live.sum())
    return models, pre


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    np.testing.assert_array_equal(y[:n], dev.win)
    w = weights(dev)
    models, pre = design(d, h)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        raw = {k: np.zeros(n) for k in models}
        used = np.zeros(n, int)
        for _, _, tr, te in folds(d, split == "maps"):
            tr = tr[pre[tr]]
            te = te[pre[te]]
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            used[te] += 1
            for k, z in models.items():
                raw[k][te] = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        np.testing.assert_array_equal(used, pre[:n].astype(int))
        preds = {k: np.clip(ref + 0.5 * (v - raw["base"]), 0, 1) for k, v in raw.items()}
        for k, p in preds.items():
            if not k.endswith("actual"):
                continue
            for a in ("base", k.replace("actual", "rotate")):
                loss = (y[:n] - p) ** 2
                rows.append(
                    dict(
                        split=split,
                        model=k,
                        baseline=a,
                        base=w @ (preds[a] - y[:n]) ** 2,
                        brier=w @ loss,
                        ece=score(p, y[:n], w)["ece"],
                        **interval(dev, w, (preds[a] - y[:n]) ** 2 - loss),
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "rolebuy.csv", index=False)
    print(result[["split", "model", "baseline", "gain", "improved"]].to_string(index=False))


if __name__ == "__main__":
    main()
