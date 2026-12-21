"""Who can get to the last observed C4 holder's position?

Score preplant openings with both teams alive, a missing live C4
holder and a previously observed carrier position. Restrict movement
checks to survivors. Incoming distances to the last observation use
directed navigation with geometric fallback. The actual dropped item's
position, inventory acquisition, and player knowledge are not observed
by this forecast. Development.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gapfresh16 import rotate
from gapmarch16 import design, estimate, labels, mixture
from gapradar16 import sites
from gapreplytiming16 import timeline
from history16 import OUT, development, load_forecasts
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def geometry(d, r, p, xyz):
    line = np.linalg.norm(p - xyz[:, None, None], axis=-1)
    route = np.zeros_like(line)
    dest = np.zeros((len(p), 2))
    root = Path.home() / ".awpy"
    cfg = json.loads((root / "maps/map-data.json").read_text())
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        err, node = tree.query(xyz[ix])
        u, index = np.unique(node, return_inverse=True)
        nav = dijkstra(adj.T, indices=u)
        gap, src = tree.query(p[ix])
        travel = nav[index[:, None, None], src]
        ok = np.isfinite(travel) & (gap < 180) & (err[:, None, None] < 180)
        route[ix] = np.where(ok, np.maximum(travel, line[ix]), line[ix])
        del nav
        for j, ids in enumerate(sites(name, tree.data, cfg["de_" + name])):
            length = dijkstra(adj.T, indices=ids, min_only=True)[node]
            direct = cKDTree(tree.data[ids]).query(xyz[ix])[0]
            dest[ix, j] = np.where((err < 180) & np.isfinite(length), np.maximum(length, direct), direct)
    assert (route >= line).all()
    return line, route, dest.min(1)


def features(d, t):
    rows, bank, info = design(d, t)
    with np.load(OUT / "gapc4drop-local.npz") as f:
        ix = np.searchsorted(f["r"], rows)
        np.testing.assert_array_equal(f["r"][ix], rows)
        available = f["available"][ix]
        assert not (available & info["known"]).any()
        ix = ix[available]
        r = rows[available]
        xyz, age, death = [f[k][ix] for k in ("xyz", "age", "death")]
        assert (age > 0).all()
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(z["r"][ix], r)
        np.testing.assert_array_equal(z["lags"][[-10, -1]], [64, 0])
        x = z["x"][ix]
    live = info["live"][available]
    pos = x[:, [-10, -1], :, :3].copy()
    # Restore a missing historical slot only from a strictly older sample.
    absent = live & (x[:, -10, :, 5] <= 0)
    for earlier in range(-11, -x.shape[1] - 1, -1):
        ok = absent & (x[:, earlier, :, 5] > 0)
        pos[:, 0][ok] = x[:, earlier, :, :3][ok]
        absent[ok] = False
    assert not absent.any()
    line, route, site = geometry(d, r, pos, xyz)
    index = np.arange(len(r))
    wrong = rotate(live)
    base = np.c_[bank["team"][available], np.log1p(age)]
    start = np.c_[base, np.exp(-site / 850)]

    def pressure(dist):
        return np.exp(-dist / 850) * live

    def access(length):
        close = pressure(length)
        top = close[:, :5].max(1)
        guard = close[:, 5:].max(1)
        return np.c_[start, top, guard, close[:, :5].sum(1), close[:, 5:].sum(1)]

    current = access(route[:, 1])
    step = ((route[:, 0] - route[:, 1]) / 250).clip(-1, 1)
    close = pressure(route[:, 1])

    def toward(step):
        data = close * step
        return np.c_[current, data[:, :5].sum(1), data[:, 5:].sum(1)]

    fastest = np.where(live, route[:, 1], np.inf).reshape(-1, 2, 5).min(2)
    assert np.isfinite(fastest).all()
    edge = fastest[:, 1] - fastest[:, 0]
    forms = dict(
        base=base,
        area=start,
        access=current,
        straight=access(line[:, 1]),
        old=access(route[:, 0]),
        move=toward(step),
        wrong=toward(step[index[:, None], wrong]),
        simple=np.c_[start, np.exp(-fastest / 850)],
    )
    return r, forms, death, age, edge


def main():
    d, h, _, _ = development()
    t = timeline(h)
    n = len(load_forecasts()[0])
    r, forms, death, age, edge = features(d, t)
    delay, y = labels(d, r, t)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        out = estimate(d, n, r, forms, delay, y, split)
        np.savez_compressed(OUT / f"gaprecovery-{split}-local.npz", r=idx, edge=edge[use], **out)
        for group, q in dict(
            all=np.ones(len(r), bool), death=death, prior=~death, old=age > 10, t_near=edge >= 350, ct_near=edge <= -350
        ).items():
            part = q[use]
            if part.sum() < 20:
                continue
            diff = setup(d, idx[part])
            for task in ("plant", "direct", "joint"):
                target = (delay[use] <= 20) if task == "plant" else y[use]
                pred = {k: dict(plant=p[:, 0], direct=p[:, 1], joint=mixture(p, p[:, 0]))[task] for k, p in out.items()}
                loss = {k: (p[part] - target[part]) ** 2 for k, p in pred.items()}
                for key, p in pred.items():
                    row = dict(
                        split=split,
                        scope=group,
                        task=task,
                        model=key,
                        n=part.sum(),
                        rate=target[part].mean(),
                        forecast=p[part].mean(),
                        brier=loss[key].mean(),
                    )
                    for ref in ("base", "area", "access", "wrong"):
                        row.update({ref + "_" + k: v for k, v in diff(loss[ref] - loss[key]).items()})
                    rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gaprecovery.csv", index=False)
    focus = table.query("scope=='all' and model in ['access','simple'] and task!='joint'")
    print(focus.iloc[:, :12].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
