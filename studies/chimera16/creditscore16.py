"""Does sharing route credit among overlapping players improve round prediction?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from routeeconomy16 import features
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    base, pre = features(d, h)
    # Last eight columns in the interaction baseline are phase-specific main effects.
    core = base["base"][:, :-8]
    actual = core[:, -6:]
    dense = core[:, :-6]
    x = h[:, -1]
    live = x[:, :, 5] > 0
    peer = peer_index(live)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]
    shot = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    step = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1, 0].any(1)
    attr = np.dstack([x[:, :, 5] / 100, x[:, :, 7] / 5000, shot, step, inv[:, :, 0], inv[:, :, 6]])
    share = np.load(OUT / "controlcredit-local.npy")
    unique = np.load(OUT / "territorycheck-local.npz")["marginal"]
    old, prev, now = share.transpose(1, 0, 2)

    def pack(z):
        a = z[:, :, None] * attr
        return a[:, :5].sum(1) - a[:, 5:].sum(1)

    np.testing.assert_allclose(pack(unique), actual, atol=1e-6)

    def swap(v):
        return np.take_along_axis(v, peer, axis=1)

    def even(v):
        per = v.reshape(len(d), 2, 5).sum(2) / live.reshape(len(d), 2, 5).sum(2)
        return np.repeat(per, 5, axis=1) * live

    models = dict(
        original=core,
        shared=np.c_[dense, pack(now)],
        rotated=np.c_[dense, pack(swap(now))],
        equal=np.c_[dense, pack(even(now))],
    )
    for k, v in [
        ("overlap", now - unique),
        ("peer_overlap", swap(now - unique)),
        ("change", now - prev),
        ("peer_change", swap(now - prev)),
        ("prior", prev - old),
    ]:
        models[k] = np.c_[core, pack(v - even(v))]
    rows = []
    for split in ("teams", "maps"):
        mix = np.load(OUT / f"territorymix-{split}-local.npz")
        state = np.load(OUT / f"territoryscore-{split}-local.npz")["state"]
        ref = np.where(pre[:n], mix["pressure_player"], mix["pressure"])
        raw = {k: np.full(n, np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            for k, z in models.items():
                raw[k][te] = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        for k, p in raw.items():
            pred = np.clip(mix["pressure"] + 0.5 * (p - state) * pre[:n], 0, 1)
            assert np.isfinite(pred).all()
            if k == "original":
                np.testing.assert_allclose(pred, ref, atol=1e-8)
            loss = (pred - y[:n]) ** 2
            rows.append(
                dict(
                    split=split,
                    model=k,
                    brier=w @ loss,
                    ece=score(pred, y[:n], w)["ece"],
                    **interval(dev, w, (ref - y[:n]) ** 2 - loss),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "creditscore.csv", index=False)


if __name__ == "__main__":
    main()
