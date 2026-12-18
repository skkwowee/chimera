"""Label the largest surviving defensive shift over three seconds toward either frozen region."""

import numpy as np
import pandas as pd
from forkpath16 import regions
from history16 import OUT, development, load_forecasts, windows
from scipy.sparse.csgraph import dijkstra
from value16 import future


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    nxt = future(windows(d, h)[0])[5]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r").astype(bool)
    ref = np.load(OUT / "forkpath-local.npz")
    ix = np.flatnonzero(ref["source"] > 0)
    use = ix[nxt[ix] >= 0]
    np.testing.assert_array_equal(h[use, -1, :, :6], h[nxt[use], 6, :, :6])
    assert (d.seconds.to_numpy()[nxt[use]] - d.seconds.to_numpy()[use] == 5).all()
    dist = np.full((len(h), 2, 2, 5), np.nan)
    for _, tree, adj, rows, _, groups in regions(d, h, zone, inv):
        r = rows[nxt[rows] >= 0]
        if len(r) == 0:
            continue
        xyz = h[nxt[r], 6:13:6, 5:, :3]
        err, node = tree.query(xyz)
        for j, roots in enumerate(groups):
            path = dijkstra(adj.T, indices=roots, min_only=True)[node]
            line = tree.__class__(tree.data[roots]).query(xyz)[0]
            dist[r, j] = np.where((err < 180) & np.isfinite(path), np.maximum(path, line), line)
    np.testing.assert_allclose(dist[use, :, 0], ref["dist"][use, :, -1, 5:, 0], atol=0.001)
    carrier = inv[use].argmax(1)
    order = ref["dist"][use, :, -1, carrier, 0].argsort(1)
    delta = dist[use, :, 0] - dist[use, :, 1]
    delta = delta[np.arange(len(use))[:, None], order]
    live = h[nxt[use], 12, 5:, 5] > 0
    displacement = np.linalg.norm(h[nxt[use], 12, 5:, :3] - h[use, -1, 5:, :3], axis=2)
    labels = np.full(len(h), 11)
    rows = []
    for threshold in (200, 300, 450):
        gain = delta - delta[:, ::-1]
        valid = live[:, None] & (displacement[:, None] >= 150) & (delta >= 150) & (gain >= threshold)
        score = np.where(valid, gain, 0).reshape(len(use), 10)
        top = score.max(1)
        chosen = np.where((score == top[:, None]).sum(1) == 1, score.argmax(1), 10)
        labels[use] = chosen
        if threshold == 300:
            ordered = dist[use][np.arange(len(use))[:, None], order]
            np.savez(
                OUT / "splitall-local.npz",
                use=use,
                before=ordered[:, :, 0],
                after=ordered[:, :, 1],
                live=live,
                shift=valid,
            )
            np.save(OUT / "splitfuture-local.npy", labels[ix])
        g = labels[ix[ix < n]]
        rows.append(
            dict(
                threshold=threshold,
                windows=len(g),
                near=(g < 5).sum(),
                far=((g >= 5) & (g < 10)).sum(),
                none=(g == 10).sum(),
                unlinked=(g == 11).sum(),
                multiple=(valid[use < n].sum((1, 2)) > 1).sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "splitfuture.csv", index=False)


if __name__ == "__main__":
    main()
