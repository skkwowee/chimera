"""Sensitivity to navigation sampling and to the identity of sole defenders."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index
from territory16 import anchors, expit, graph, summarize


def samples(d, h):
    checks = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    val = np.empty((len(d), 3, 2, 2, 5), "f")
    marginal = np.zeros((len(d), 10), "f")
    for name, ix in d.groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checks[name]["sha256"]
        tree, adj = graph(path)
        for k, (size, seed) in enumerate([(128, 0), (128, len(tree.data) // 2), (256, None)]):
            points, table, central = anchors(tree, adj, size, seed)
            for start in range(0, len(ix), 256):
                r = ix[start : start + 256]
                x = h[r, -1]
                live = x[:, :, 5] > 0
                err, node = tree.query(x[:, :, :3])
                line = np.linalg.norm(x[:, :, None, :3] - points, axis=3)
                nav = table[node]
                dist = np.where((err[:, :, None] < 180) & np.isfinite(nav), np.maximum(nav, line), line)
                dist = np.where(live[:, :, None], dist, 1e5)
                val[r, k] = summarize(dist, np.stack([central, np.roll(central, 37)]))
                if k == 2:
                    team = dist.reshape(len(r), 2, 5, -1)
                    a, b = np.partition(team, 1, axis=2)[:, :, :2].transpose(2, 0, 1, 3)
                    loss = expit((a[:, ::-1] - a) / 250) - expit((a[:, ::-1] - b) / 250)
                    share = (team.argmin(2)[:, :, None, :] == np.arange(5)[None, None, :, None]) * loss[:, :, None, :]
                    marginal[r] = (share * central).sum(3).reshape(len(r), 10)
    np.testing.assert_allclose(val[:, 2, 0, :, 3], marginal.reshape(len(d), 2, 5).sum(2), atol=1e-6)
    np.savez(OUT / "territorycheck-local.npz", val=val, marginal=marginal)
    return val, marginal


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    val, m = samples(d, h)
    w = weights(dev)
    y = d.win.to_numpy()
    x = h[:, -1]
    live = x[:, :, 5] > 0
    peer = peer_index(live)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]

    def diff(v):
        return v[:, :5].sum(1).astype(float) - v[:, 5:].sum(1)

    base = np.c_[context(d, h)[1], diff(inv[:, :, 6]), diff(inv[:, :, 6:10].any(2)), diff(live) == 0]

    def pack(z):
        return np.c_[base, z, z * x[:, 0, 13, None]]

    v = val[:, :, :, 0] - val[:, :, :, 1]
    original = np.load(OUT / "territory-local.npy")[:, -1, 1, 1]
    actual = original[:, 0] - original[:, 1]
    models = {
        "state": base,
        "original": pack(actual),
        "seed0": pack(v[:, 0, 0]),
        "seed1": pack(v[:, 1, 0]),
        "dense": pack(v[:, 2, 0]),
        "shift": pack(v[:, 2, 1]),
        "area": pack(v[:, 2, 0, :1]),
        "front": pack(v[:, 2, 0, :3]),
    }
    shots = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    step = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1, 0].any(1)
    acts = np.dstack([x[:, :, 5] / 100, x[:, :, 7] / 5000, shots, step, inv[:, :, 0], inv[:, :, 6]])
    for label, share in [("player", m), ("peer", np.take_along_axis(m, peer, axis=1))]:
        models[label] = np.c_[models["dense"], diff(share[:, :, None] * acts)]
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"conversion-{split}-local.npz")["current_awp"]
        raw = {k: np.full(n, np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            for k, z in models.items():
                raw[k][te] = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]
        for k in models:
            if k == "state":
                continue
            ctrl = "dense" if k in ("player", "peer") else "state"
            p = (ref + 0.5 * (raw[k] - raw[ctrl])).clip(0, 1)
            assert np.isfinite(p).all()
            loss = (p - y[:n]) ** 2
            gain = (ref - y[:n]) ** 2 - loss
            omit = [np.average(gain, weights=w * (dev["map"] != name)) for name in dev["map"].unique()]
            rows.append(
                dict(
                    split=split,
                    model=k,
                    control=ctrl,
                    brier=w @ loss,
                    ece=score(p, y[:n], w)["ece"],
                    omit_min=min(omit),
                    omit_max=max(omit),
                    **interval(dev, w, gain),
                )
            )
        np.savez(OUT / f"territoryscore-{split}-local.npz", **raw)
    pd.DataFrame(rows).to_csv(OUT / "territorycheck.csv", index=False)


if __name__ == "__main__":
    main()
