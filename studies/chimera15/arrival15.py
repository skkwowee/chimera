"""Cross-fit two frequent objective regions from other training replays per map."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from swing15 import DEST, partition
from territory15 import graph


def regions(nodes, paths):
    if len(nodes) < 4:
        return None
    d = paths[nodes[:, None], nodes]
    support = (d < 450).sum(1)
    first = support.argmax()
    ok = (d[first] > 900) & np.isfinite(d[first])
    second = np.where(ok, support, -1).argmax()
    if not ok[second] or min(support[first], support[second]) < 2:
        return None
    return nodes[[first, second]]


def main():
    from features14 import development

    d, h, _, _ = development()
    d = d.copy()
    d["demo"] = d.series.astype(str) + "/" + d.demo
    obs = pd.read_csv(DEST / "objective_local.csv")
    splits = [partition(d, i) for i in range(8)]
    cache = np.zeros((8, len(d), 5, 10, 2, 2), np.float32)
    rows = []
    for name, group in d.groupby("map"):
        tree, paths = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        center = tree.data
        local = obs[obs.demo.isin(group.demo)]
        _, nodes = tree.query(local[["user_X", "user_Y", "user_Z"]].to_numpy())
        all_demos = set(group.demo)
        for fold, (tr, te) in enumerate(splits):
            train = set(d.iloc[tr].demo) & all_demos
            test = set(d.iloc[te].demo) & all_demos
            assert not train & test
            for demo, chunk in group.groupby("demo"):
                if demo not in train | test:
                    continue
                donors = train - {demo}
                assert not donors & test and demo not in donors
                sites = regions(nodes[local.demo.isin(donors).to_numpy()], paths)
                ix = chunk.index.to_numpy()
                rows.append(dict(fold=fold, map=name, test=demo in test, available=sites is not None, windows=len(ix)))
                if sites is None:
                    continue
                xyz = h[ix, ::4, :, :3].reshape(-1, 3)
                error, node = tree.query(xyz)
                direct = cdist(xyz, center[sites])
                route = paths[node[:, None], sites]
                route = np.where((error[:, None] < 180) & np.isfinite(route), np.maximum(direct, route), direct)
                cache[fold, ix] = np.stack([route, direct], -1).reshape(-1, 5, 10, 2, 2) / 1500
        print(name, flush=True)
    assert np.isfinite(cache).all()
    np.save(DEST / "arrival.npy", cache)
    audit = pd.DataFrame(rows).groupby(["map", "test", "available"], as_index=False).windows.sum()
    print(audit[audit.test].to_string(index=False))
    audit.to_csv(DEST / "arrival_coverage.csv", index=False)


if __name__ == "__main__":
    main()
