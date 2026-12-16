"""Estimate access to fixed map regions with and without each active player."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from swing15 import DEST

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chimera13"))
from geometry import graph


def summarize(dist, alive):
    a = np.where(alive[..., None], dist, 1e6).reshape(len(dist), 2, 5, -1)
    best = a.min(2)
    other = best[:, ::-1]
    second = np.partition(a, 1, axis=2)[:, :, 1]
    first = a == best[:, :, None]
    own = (best + 100 < other) & (best < 1500)
    exclusive = first & own[:, :, None] & ~((second + 100 < other) & (second < 1500))[:, :, None]
    share = exclusive.mean(-1)
    assert (exclusive.sum(2) <= 1).all()
    features = np.stack(
        [
            own.mean(-1),
            ((best < 1000) & (other < 1000)).mean(-1),
            (best < 750).mean(-1),
            (second < 750).mean(-1),
            share.sum(2),
            share.max(2),
            share.std(2),
        ],
        -1,
    )
    return features.reshape(len(a), -1), share.reshape(len(a), 10), own


def main():
    from features14 import development

    d, h, _, _ = development()
    out = {}
    for name, rows in d.groupby("map"):
        tree, paths = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        center = tree.data
        connected = np.isfinite(paths).sum(1)
        root = connected.argmax()
        valid = np.isfinite(paths[root])
        chosen = [root]
        nearest = paths[root].copy()
        for _ in range(127):
            idx = np.where(valid, nearest, -1).argmax()
            chosen.append(idx)
            nearest = np.minimum(nearest, paths[idx])
        assert len(set(chosen)) == 128
        direct = cdist(center, center[chosen]).astype(np.float32)
        route = np.maximum(paths[:, chosen], direct)
        route = np.where(np.isfinite(route), route, direct)
        for ix in np.array_split(rows.index.to_numpy(), max(1, len(rows) // 192)):
            x = h[ix, ::4].reshape(-1, 10, 14)
            error, node = tree.query(x[..., :3])
            for tag, table in [("direct", direct), ("route", route)]:
                dist = table[node]
                bad = error >= 180
                dist[bad] = cdist(x[bad, :3], center[chosen])
                f, person, own = summarize(dist, x[:, :, 5] > 0)
                own = own.reshape(len(ix), 5, 2, 128)
                flow = np.stack([(own[:, 1:] & ~own[:, :-1]).mean(-1), (~own[:, 1:] & own[:, :-1]).mean(-1)], -1)
                for key, v in [
                    ("scene", f.reshape(len(ix), 5, 14)),
                    ("person", person.reshape(len(ix), 5, 10)),
                    ("flow", flow),
                ]:
                    k = tag + "_" + key
                    if k not in out:
                        out[k] = np.full((len(d), *v.shape[1:]), np.nan, np.float32)
                    out[k][ix] = v
        print(name, len(rows), len(center), valid.sum(), flush=True)
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(DEST / "territory.npz", **out)


if __name__ == "__main__":
    main()
