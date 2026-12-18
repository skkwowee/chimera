"""Postplant access to the observed bomb. Fold-trained adjustments on development only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from createdspace16 import routes
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from pairpaths16 import graph
from retakeintent16 import design
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from territory16 import anchors


def fields(d, h, ix):
    checks = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    xyz = h[ix, -1, :, :3]
    live = h[ix, -1, :, 5] > 0
    bomb = np.load(DEST / "clock_local.npy")[ix, 1:]
    assert (h[ix, -1, 0, 13] > 0).all() and np.isfinite(bomb).all()
    result = {}
    for name, r in d.iloc[ix].reset_index(drop=True).groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checks[name]["sha256"]
        tree, adj = graph(path)
        pts, table, central = anchors(tree, adj, 256)
        dist = routes(tree, pts, table, xyz[r])
        err, roots = tree.query(bomb[r])
        unique, back = np.unique(roots, return_inverse=True)
        nav = dijkstra(adj.T, indices=unique)
        direct = np.linalg.norm(pts[None] - bomb[r, None], axis=2)
        path_to = nav[back[:, None], tree.query(pts)[1][None, :]]
        tail = np.where((err[:, None] < 180) & np.isfinite(path_to), np.maximum(direct, path_to), direct)
        team = np.where(live[r, :, None], dist, 1e5).reshape(len(r), 2, 5, -1)
        first = np.partition(team, 1, axis=2)[:, :, :2]
        a, b = first[:, :, 0], first[:, :, 1]
        control = expit((a[:, ::-1] - a) / 250)
        backup = expit((a[:, ::-1] - b) / 250)
        front = 4 * control * (1 - control) * np.exp(-a / 1200)
        # Relative excess to the best route sampled through any anchor.
        route = a + tail[:, None]
        corridor = np.exp(-(route - route.min(2, keepdims=True)) / 350)
        radius = np.exp(-tail / 550)
        ct = corridor[:, 1] * central
        masks = dict(
            generic=np.broadcast_to(central, direct.shape),
            bomb=central * radius,
            line=central * np.exp(-direct / 550),
            ct=ct,
            t=corridor[:, 0] * central,
            shift=np.roll(ct, 37, axis=1),
            final=ct * radius,
        )
        for key, m in masks.items():
            w = m / m.sum(1, keepdims=True)
            z = np.stack([((v[:, 0] - v[:, 1]) * w).sum(1) for v in (control, backup, front, front * backup)], axis=1)
            if key not in result:
                result[key] = np.full((len(ix), z.shape[1]), np.nan)
            result[key][r] = z
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, x = design(h, True)
    feature = fields(d, h, ix)
    y = d.win.to_numpy()
    test = ix[ix < n]
    f = dev.iloc[test]
    w = weights(dev)[test]
    mass = w.sum()
    w = w / mass
    assert np.array_equal(dev.win.to_numpy(), y[:n])
    models = {"base": x["attack"]}
    for key, z in feature.items():
        models[key] = np.c_[x["attack"], z]
    rows = []
    for split in ("teams", "maps"):
        pred = {k: np.full(len(test), np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.isin(ix, tr)
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not np.intersect1d(tr, te).size
            for k, z in models.items():
                pred[k][b] = LogisticRegression(C=0.1, max_iter=400).fit(z[a], y[ix[a]]).predict_proba(z[b])[:, 1]
        pressure = np.load(OUT / f"territorymix-{split}-local.npz")["pressure"][test]
        forecasts = {k: np.clip(pressure + 0.5 * (p - pred["base"]), 0, 1) for k, p in pred.items()}
        for key, p in forecasts.items():
            assert np.isfinite(p).all()
            loss = (p - y[test]) ** 2
            for ref in ("base", "generic"):
                gain = (forecasts[ref] - y[test]) ** 2 - loss
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        reference=ref,
                        windows=len(test),
                        mass=mass,
                        brier=w @ loss,
                        ece=score(p, y[test], w)["ece"],
                        overall_gain=mass * (w @ gain),
                        **interval(f, w, gain),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bombcontrol.csv", index=False)
    print(out[out.reference == "base"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
