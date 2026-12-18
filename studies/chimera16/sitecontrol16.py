"""Compare routes from occupied positions to both previously observed objective regions."""

import numpy as np
import pandas as pd
from createdspace16 import routes
from forkpath16 import regions
from history16 import OUT, development, load_forecasts
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit
from social16 import peer_index
from territory16 import anchors


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r").astype(bool)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    fork = np.load(OUT / "forkpath-local.npz")
    known = fork["source"]
    length = fork["dist"][:, :, -1, :, 0]
    live = h[:, -1, :, 5] > 0
    peer = peer_index(live)
    last = None
    features = np.full((len(d), 2, 6, 4), np.nan, "f")
    summary = []
    for name, tree, adj, r, number, groups in regions(d, h, zone, inv):
        assert (known[r] == number - 1).all() and (known[r] < d.iloc[r]["round"].to_numpy()).all()
        if last != name:
            points, table, c = anchors(tree, adj, 256)
            ids = tree.query(points)[1]
            last = name
        path = routes(tree, points, table, h[r, -1, :, :3])
        z = np.where(live[r, :, None], path, 1e5).reshape(len(r), 2, 5, -1)
        front, second = np.partition(z, 1, axis=2)[:, :, :2].transpose(2, 0, 1, 3)
        t, ct = front.transpose(1, 0, 2)
        control = expit((ct - t) / 250)
        backup = expit((second[:, 1] - second[:, 0]) / 250)
        contest = 4 * control * (1 - control)
        local = np.stack(
            [control, backup, contest, contest * (expit((ct - second[:, 0]) / 250) - expit((t - second[:, 1]) / 250))],
            2,
        )
        row = np.arange(len(r))
        carrier = inv[r].argmax(1)
        fake = peer[r, carrier]
        for k, roots in enumerate(groups):
            dest = dijkstra(adj.T, indices=roots, min_only=True)[ids]
            direct = tree.__class__(tree.data[roots]).query(points)[0]
            dest = np.where(np.isfinite(dest), np.maximum(direct, dest), direct)
            excess = np.maximum(path + dest - length[r, k, :, None], 0)
            corridor = np.exp(-excess / 220) * live[r, :, None]
            # Retain positive mass in peripheral areas, even if centrality is zero.
            density = 0.5 / len(c) + 0.5 * c
            for m, v in enumerate(
                [
                    corridor[row, carrier],
                    corridor[row, fake],
                    corridor[:, :5].max(1),
                    corridor[:, 5:].max(1),
                    np.broadcast_to(np.exp(-dest / 600), (len(r), len(c))),
                    np.ones((len(r), len(c))),
                ]
            ):
                w = v * density
                assert (w.sum(1) > 0).all()
                w /= w.sum(1, keepdims=True)
                features[r, k, m] = (local * w[:, :, None]).sum(1)
    r = np.flatnonzero(known > 0)
    assert np.isfinite(features[r]).all()
    np.testing.assert_allclose(features[r, 0, 5], features[r, 1, 5])
    order = length[r, :, inv[r].argmax(1)].argsort(1)
    data = features[r[:, None], order]
    np.savez(OUT / "sitecontrol-local.npz", ix=r, data=data)
    for group, mask in [("scored", r < n), ("extra", r >= n)]:
        for m, key in enumerate(["carrier", "peer", "attack", "defense", "site", "neutral"]):
            a, b = data[mask, :, m, 0].T
            summary.append(
                dict(group=group, mode=key, windows=len(a), near=a.mean(), far=b.mean(), gap=abs(a - b).mean())
            )
    pd.DataFrame(summary).to_csv(OUT / "sitecontrol.csv", index=False)


if __name__ == "__main__":
    main()
