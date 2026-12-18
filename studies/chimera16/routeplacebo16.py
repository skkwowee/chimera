"""Shuffle traffic weights over the same points, refitting the area-only model."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from createdspace16 import routes
from history16 import OUT, development, folds, load_forecasts
from order16 import context, weights
from sklearn.linear_model import LogisticRegression
from territory16 import anchors, expit, graph


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    checks = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    area = np.empty((len(d), 32), "f")
    rng = np.random.default_rng(16017)
    x = h[:, -1]
    live = x[:, :, 5] > 0
    for name, ix in d.groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checks[name]["sha256"]
        tree, adj = graph(path)
        pts, table, c = anchors(tree, adj, 256)
        weights_by_node = np.stack([c] + [rng.permutation(c) for _ in range(31)]).T
        for start in range(0, len(ix), 256):
            r = ix[start : start + 256]
            dist = routes(tree, pts, table, x[r, :, :3])
            closest = np.where(live[r, :, None], dist, 1e5).reshape(len(r), 2, 5, -1).min(2)
            area[r] = (
                expit((closest[:, 1] - closest[:, 0]) / 250) - expit((closest[:, 0] - closest[:, 1]) / 250)
            ) @ weights_by_node
    a = np.load(OUT / "territorycheck-local.npz")["val"][:, 2, 0, :, 0]
    np.testing.assert_allclose(area[:, 0], a[:, 0] - a[:, 1], atol=1e-6)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]

    def diff(z):
        return z[:, :5].sum(1).astype(float) - z[:, 5:].sum(1)

    base = np.c_[context(d, h)[1], diff(inv[:, :, 6]), diff(inv[:, :, 6:10].any(2)), diff(live) == 0]
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"conversion-{split}-local.npz")["current_awp"]
        state = np.load(OUT / f"territoryscore-{split}-local.npz")["state"]
        parts = list(folds(d, split == "maps"))
        for k, v in enumerate(area.T):
            z = np.c_[base, v, v * x[:, 0, 13]]
            p = np.full(n, np.nan)
            for _, _, tr, te in parts:
                if not len(te):
                    continue
                p[te] = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
            assert np.isfinite(p).all()
            pred = (ref + 0.5 * (p - state)).clip(0, 1)
            loss = (pred - y[:n]) ** 2
            rows.append(dict(split=split, shuffle=k, brier=w @ loss, gain=w @ ((ref - y[:n]) ** 2 - loss)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "routeplacebo.csv", index=False)
    for name, g in out.groupby("split"):
        print(name, g.iloc[0].gain, g.gain.iloc[1:].median(), (g.gain > g.iloc[0].gain).sum())


if __name__ == "__main__":
    main()
