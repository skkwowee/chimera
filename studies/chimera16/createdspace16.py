"""Link an emitter, a moving opponent and a different teammate approaching vacated space."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from pairpaths16 import graph
from scipy.special import expit
from social16 import peer_index
from territory16 import anchors


def routes(tree, points, table, x):
    err, node = tree.query(x)
    line = np.linalg.norm(x[:, :, None, :] - points, axis=3)
    nav = table[node]
    return np.where((err[:, :, None] < 180) & np.isfinite(nav), np.maximum(nav, line), line)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    checks = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    steps = np.load(OUT / "demosound-local.npz")["events"][:, -4, :, 1]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, 0] > 0
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -5:-3]
    live = h[:, -1, :, 5] > 0
    peer = peer_index(live)
    parts = []
    for name, ix in d.groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checks[name]["sha256"]
        tree, adj = graph(path)
        points, table, w = anchors(tree, adj)
        for start in range(0, len(ix), 192):
            r = ix[start : start + 192]
            # Only current survivors, even in earlier samples. A death cannot itself create a vacancy.
            dist = np.stack([routes(tree, points, table, h[r, t, :, :3]) for t in (-7, -5, -4, -2, -1)], 1)
            dist = np.where(live[r, None, :, None], dist, 1e5).reshape(len(r), 5, 2, 5, -1)
            close = dist.min(3)
            nearest = dist.argmin(3)
            for s in (0, 1):
                other = 1 - s
                a = close[:, 3, s]

                def gain(t, u, other=other, a=a, close=close):
                    return (expit((close[:, u, other] - a) / 250) - expit((close[:, t, other] - a) / 250)).clip(min=0)

                for label, t, u in [("after", 2, 3), ("before", 0, 1)]:
                    # Opponent j was closest before moving. Ally b is closest before the final half second.
                    g = gain(t, u) * w
                    row, k = np.where((g > 1e-7) & (a < 1500))
                    j = nearest[row, t, other, k] + 5 * other
                    b = nearest[row, 3, s, k] + 5 * s
                    v = dist[row, :, s, b % 5, k]
                    progress = (v[:, 3] - v[:, 4]).clip(-125, 125) / 125
                    prior = (v[:, 1] - v[:, 2]).clip(-125, 125) / 125
                    f = pd.DataFrame(
                        dict(r=r[row], j=j, b=b, mass=g[row, k], advance=g[row, k] * progress, prior=g[row, k] * prior)
                    )
                    f = f.groupby(["r", "j", "b"], as_index=False).sum()
                    f["period"] = label
                    parts.append(f)
    pairs = pd.concat(parts, ignore_index=True)
    r, j, b = [pairs[k].to_numpy() for k in ["r", "j", "b"]]
    i = 5 * (b[:, None] // 5) + np.arange(5)
    row = r[:, None]
    valid = live[row, i] & (i != b[:, None])
    src = h[row, -4, i, :3]

    def distance(t):
        return np.linalg.norm(h[r, t, j, None, :3] - src, axis=2)

    post = distance(-4) - distance(-2)
    prior = distance(-7) - distance(-5)
    e = steps[row, i]
    lag = e[:, :, 1:2] / 32
    listener = h[r, -4, j, None, :3] * (1 - lag) + h[r, -5, j, None, :3] * lag
    step = (e[:, :, 0] > 0) & (np.linalg.norm(listener - e[:, :, 3:], axis=2) <= e[:, :, 2])
    gun = fire[row, i] & (distance(-4) <= 1500)
    seen = view[r, :, j].any(1)[np.arange(len(r))[:, None], i]
    assert step.shape == gun.shape == seen.shape == valid.shape
    features = {}
    for key, cue in [
        ("step", step),
        ("gun", gun),
        ("seen", seen),
        ("moving", np.linalg.norm(src - h[row, -5, i, :3], axis=2) > 70),
    ]:
        use = valid & cue
        features[key] = use.any(1)
        features[key + "_draw"] = (use & (post > 50)).any(1)
        features[key + "_trend"] = (use & (prior > 50)).any(1)
        fake = np.take_along_axis(cue, peer[row, i] % 5, axis=1)
        features[key + "_wrong"] = (valid & fake & (post > 50)).any(1)
    features["all"] = np.ones(len(pairs), bool)
    rows = []
    values = {}
    for period in ("after", "before"):
        for key, flag in features.items():
            use = (pairs.period == period).to_numpy() & flag
            v = pairs.loc[use]
            z = np.zeros((len(d), 10, 3), dtype="f")
            np.add.at(z, (r[use], b[use]), v[["mass", "advance", "prior"]].to_numpy())
            values[period + "_" + key] = z
            for scope, idx in [("scored", r[use] < n), ("extra", r[use] >= n)]:
                q = v[idx]
                if not len(q):
                    continue
                rows.append(
                    dict(
                        period=period,
                        cue=key,
                        scope=scope,
                        windows=q.r.nunique(),
                        links=len(q),
                        mass=q.mass.sum(),
                        before=125 * q.prior.sum() / q.mass.sum(),
                        after=125 * q.advance.sum() / q.mass.sum(),
                    )
                )
    np.savez(OUT / "createdspace-local.npz", **values)
    pd.DataFrame(rows).to_csv(OUT / "createdspace.csv", index=False)


if __name__ == "__main__":
    main()
