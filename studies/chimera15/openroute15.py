"""Compare directed and straight distances to paths from previous regulation openings."""

import numpy as np
import pandas as pd
from anchorpath15 import graph
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from openingref15 import predict
from quietgate15 import gate
from repeatimpact15 import references
from scipy.sparse.csgraph import dijkstra
from stackmark15 import inputs
from swing15 import DEST, weights


def measure(d, h):
    pos = h[:, ::4, :, :3].reshape(-1, 5, 2, 5, 3).astype(float)
    live = (h[:, -1, :, 5] > 0).reshape(-1, 2, 5)
    full = live.all((1, 2))
    rounds = d["round"].to_numpy()
    seconds = d.seconds.to_numpy()
    count = np.zeros(len(d), int)
    methods = ("direct", "forward", "reverse", "undirected")
    blocks = {k: np.zeros((len(d), 12)) for k in methods}
    for name, frame in d.groupby("map"):
        tree, adj = graph(name)
        error, node = tree.query(pos[frame.index])
        table = {
            k: dijkstra(mat, directed=directed).astype(np.float32)
            for k, mat, directed in (
                ("forward", adj, True),
                ("reverse", adj.T.tocsr(), True),
                ("undirected", adj, False),
            )
        }
        for ix in frame.groupby(["series", "demo", (frame["round"] - 1) // 12]).indices.values():
            rows = frame.index.to_numpy()[ix]
            if rounds[rows[0]] > 24:
                continue
            prior = []
            for k in sorted(set(rounds[rows])):
                ids = ix[rounds[rows] == k]
                current = frame.index.to_numpy()[ids]
                if prior:
                    past = frame.index.to_numpy()[prior]
                    assert (rounds[past] < k).all()
                    mask = live[past, :, None, :]
                    for i, b in zip(current[full[current]], ids[full[current]]):
                        count[i] = len(prior)
                        direct = np.linalg.norm(pos[i, None, :, :, :, None, :] - pos[past, :, :, None, :, :], axis=-1)
                        trusted = (error[prior, :, :, None, :] < 180) & (error[b, None, :, :, :, None] < 180)
                        for key in methods:
                            cost = direct
                            if key != "direct":
                                cost = table[key][node[prior, :, :, None, :], node[b, None, :, :, :, None]]
                                cost = np.where(trusted & np.isfinite(cost), np.maximum(cost, direct), direct)
                            a = cost.mean(1) / 1000
                            means = (a * mask).sum((2, 3)) / (mask.sum((2, 3)) * 5)
                            maxima = (a * mask).max((2, 3))
                            blocks[key][i] = np.tile(np.stack([means, maxima], -1).mean(0).ravel(), 3)
                prior.append(ids[np.argmin(seconds[current])])
        print(name, flush=True)
        del table
    return count, blocks


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    ref = references(d, h, y, dev, m, x)
    count, blocks = measure(d, h)
    state = np.c_[x, count, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    w = weights(dev)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    baseline = pd.read_csv(DEST / "openingaudit.csv")
    rows = []
    for split in ("teams", "maps"):
        for task, t in (
            ("change", np.where(y < 3, y != 1, -1)),
            ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1)),
            ("win", d.win.to_numpy()),
        ):
            scores = predict(d, state, blocks, count > 0, t, n, split)
            models = {"candidate": m["candidate"]["win"][:, 1]} if task == "win" else ref
            truth = t[:n] if task == "win" else np.eye(5)[y[:n]]
            for block, q in models.items():
                losses = {"base": ((q - truth) ** 2).reshape(n, -1).sum(1)}
                for key, delta in scores.items():
                    p = update(q, delta, task)
                    losses[key] = ((p - truth) ** 2).reshape(n, -1).sum(1)
                if task == "change":
                    prior = baseline.query("control=='mean' and split==@split and block==@block")
                    np.testing.assert_allclose(w @ losses["direct"], prior.reference.item(), atol=1e-8, rtol=0)
                for ctrl, key in (
                    ("base", "direct"),
                    ("base", "forward"),
                    ("direct", "forward"),
                    ("reverse", "forward"),
                    ("undirected", "forward"),
                ):
                    diff = losses[ctrl] - losses[key]
                    by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            block=block,
                            control=ctrl,
                            recipe=key,
                            reference=w @ losses[ctrl],
                            brier=w @ losses[key],
                            quiet=w @ (quiet * diff),
                            maps=(by > 0).sum(),
                            **interval(dev, w, diff),
                        )
                    )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "openroute.csv", index=False)


if __name__ == "__main__":
    main()
