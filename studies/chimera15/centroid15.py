"""Do recurring group movements help predict winners beyond phase and economy?"""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from quietgate15 import gate
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def features(h):
    # Retain the same currently active players throughout each trajectory.
    alive = (h[:, -1, :, 5] > 0).reshape(-1, 1, 2, 5)
    pos = h[:, ::4, :, :3].reshape(-1, 5, 2, 5, 3) / 1000
    assert (alive.sum(3) > 0).all()
    center = (pos * alive[..., None]).sum(3) / alive.sum(3)[..., None]
    radius = np.linalg.norm(pos - center[:, :, :, None], axis=-1)
    spread = (radius * alive).sum(3) / alive.sum(3)
    extent = (radius * alive).max(3)
    gap = np.linalg.norm(center[:, :, 0] - center[:, :, 1], axis=-1)
    drift = np.linalg.norm(center - center[:, -1:], axis=-1)
    return np.concatenate([gap[..., None], spread, extent, drift], axis=-1)


def main():
    from features14 import development, make_blocks

    d, h, r, _ = development()
    dev, _, models = load_forecasts()
    n = len(dev)
    y = d.win.to_numpy()
    base = models["candidate"]["win"][:, 1]
    b = make_blocks(d, h, r)
    quiet = gate(h, np.load(DEST / "observed_local.npy", mmap_mode="r"))[:n]
    live = (h[:n, -1, :, 5] > 0).all(1)
    fixed = np.c_[b["phase"], b["economy"], h[:, -1, 0, 13], np.load(DEST / "clock_local.npy")[:, 0]]
    z = features(h)
    moved = h[:100].copy()
    moved[..., :3] += 1000
    np.testing.assert_allclose(features(moved), z[:100], atol=1e-5)
    order = [3, 1, 2, 4, 0, 6, 7, 8, 5, 9]
    np.testing.assert_allclose(features(h[:100, :, order]), z[:100], atol=1e-5)
    scramble = np.random.default_rng(15).random((len(h), 3)).argsort(1) + 1
    shuffled = z.copy()
    shuffled[:, 1:4] = z[np.arange(len(h))[:, None], scramble]
    variants = {
        "state": None,
        "now": z[:, -1, :5],
        "unordered": shuffled.reshape(len(h), -1),
        "history": z.reshape(len(h), -1),
    }
    rows = []
    for split in ("teams", "maps"):
        predictions = {key: np.full(n, np.nan) for key in variants}
        for f in range(8):
            tr, te = partition(d, f)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr if name is None else tr[~same[tr]]
                test = te if name is None else te[same[te]]
                wt = round_weights(d.iloc[train])

                def scale(x, train=train):
                    return ((x - x[train].mean(0)) / x[train].std(0).clip(min=1e-4)).clip(-6, 6)

                state = scale(fixed)
                for key, x in variants.items():
                    v = state
                    if x is not None:
                        a = scale(x).astype(np.float32)
                        fit = KMeans(n_clusters=12, random_state=1515, n_init=2, max_iter=80).fit(
                            a[train], sample_weight=wt
                        )
                        membership = np.eye(12)[fit.predict(a)]
                        v = np.c_[state, scale(membership)]
                    model = LogisticRegression(C=0.005, max_iter=300).fit(
                        v[train], y[train], sample_weight=wt / wt.mean()
                    )
                    predictions[key][test] = model.predict_proba(v[test])[:, 1]
            print(split, f, flush=True)
        assert all(np.isfinite(v).all() for v in predictions.values())
        for group, mask in (("all", np.ones(n, bool)), ("quiet_ten", quiet), ("reduced", ~live)):
            frame = dev[mask]
            w = weights(frame)
            for ctrl, p in (
                ("state", predictions["state"]),
                ("now", predictions["now"]),
                ("unordered", predictions["unordered"]),
                ("candidate", base),
            ):
                q = predictions["history"]
                old = (p[mask] - y[:n][mask]) ** 2
                new = (q[mask] - y[:n][mask]) ** 2
                by = pd.Series(w * (old - new)).groupby(frame["map"].to_numpy()).sum()
                rows.append(
                    dict(
                        split=split,
                        group=group,
                        control=ctrl,
                        n=len(frame),
                        reference=w @ old,
                        brier=w @ new,
                        maps=(by > 0).sum(),
                        **interval(frame, w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "centroid.csv", index=False)


if __name__ == "__main__":
    main()
