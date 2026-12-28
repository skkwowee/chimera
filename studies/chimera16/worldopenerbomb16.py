"""Navigation access to bombsites and last verified carrier in intact 5v4s. Development only."""

import json
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from gapradar16 import graph, sites
from history16 import OUT
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.special import expit
from worldallychoice16 import assign, compare, evaluate, main, study


@lru_cache(maxsize=1)
def routes():
    root = Path.home() / ".awpy"
    info = json.loads((root / "maps/map-data.json").read_text())
    result = {}
    from gapradar16 import BOUNDS

    for m in BOUNDS:
        tree, adj = graph(root / "navs" / f"de_{m}.json")
        result[m] = (
            tree,
            [
                (cKDTree(tree.data[s]), dijkstra(adj.T, indices=s, min_only=True))
                for s in sites(m, tree.data, info["de_" + m])
            ],
        )
    return result


def locate(d, r, t, ix):
    x = t["now"][ix]
    elapsed = t["clock"][ix]
    cut = t["tick"][ix] + 64
    start = cut - np.rint(elapsed * 64).astype(int)
    planted = x[:, :, 13].any(1)
    carrier = np.full(len(r), -1)
    drop = np.zeros(len(r), bool)
    coords = np.zeros((len(r), 3))
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    assert len(inv) == len(d)
    keys = d.groupby(["series", "demo", "round"]).indices
    for (series, demo), ids in d.iloc[r].groupby(["series", "demo"]).indices.items():
        key = f"{series}_{demo}.npz"
        with np.load(OUT / "riebeckite_local" / "crocoiteeuclasegaledrop" / key) as z:
            drops = z["bomb_dropped"]
            picks = z["bomb_pickup"][:, 0]
        with np.load(OUT / "smokecenters_local" / key) as z:
            bounds = z["rounds"]
        for j in ids:
            rnd = d["round"].iloc[r[j]]
            assert start[j] == bounds[rnd - 1, 0]
            if planted[j]:
                continue
            dr = drops[(drops[:, 0] >= start[j]) & (drops[:, 0] <= cut[j])]
            pu = picks[(picks >= start[j]) & (picks <= cut[j])]
            last = dr[:, 0].max(initial=-1)
            picked = pu.max(initial=-1)
            if last >= 0 and last >= picked:
                point = dr[dr[:, 0] == last, 1:]
                if last > picked and len(point) == 1 and np.isfinite(point).all() and np.linalg.norm(point) > 1:
                    drop[j] = True
                    coords[j] = point[0]
                continue
            rows = keys[(series, demo, rnd)]
            ticks = start[j] + 64 * d.seconds.to_numpy()[rows]
            valid = (ticks <= cut[j]) & (ticks >= max(picked, last))
            if not valid.any():
                continue
            row = rows[np.argmax(np.where(valid, ticks, -1))]
            who = np.flatnonzero(inv[row, -1, :5, 0])
            if len(who) == 1 and x[j, who[0], 5] > 0:
                carrier[j] = who[0]
                coords[j] = x[j, who[0], :3]
    positions = np.concatenate([x[:, :, :3], coords[:, None]], 1)
    dist = np.zeros((len(r), 11, 2))
    for m, ids in d.iloc[r].groupby("map").indices.items():
        tree, targets = routes()[m]
        err, node = tree.query(positions[ids])
        for h, (zone, length) in enumerate(targets):
            direct = zone.query(positions[ids])[0]
            nav = length[node]
            dist[ids, :, h] = np.where((err < 180) & np.isfinite(nav), np.maximum(direct, nav), direct)
    return carrier, drop, dist


def audit(rows, calls, t, ix, k, q, team, enemy, full, d, r, use, split, train, fold, model, truth, win, rich):
    x = t["now"][ix]
    opener = x[q, k]
    elapsed = t["clock"][ix]
    planted = x[:, :, 13].any(1)
    side = np.where(k < 5, 1.0, -1.0)
    pressure = np.where(planted, 0, (60 - np.maximum(115 - elapsed, 0)) / 60)

    def totals(x):
        return x[:, :, [5, 6, 7]].sum(1) / np.array([100, 100, 4500])

    diff = totals(np.concatenate([team, opener[:, None]], 1)) - totals(enemy)
    relative = np.c_[np.ones(len(q)), k < 5, elapsed / 100, opener[:, 5] / 100, opener[:, 7] / 4500, diff]
    phase = np.c_[relative, planted, side * planted, side * pressure]
    carrier, drop, dist = locate(d, r, t, ix)
    held = carrier >= 0
    known = held | drop
    live = x[:, :, 5] > 0
    route = np.where(live[:, :, None], dist[:, :10], 1e6)
    ts, ct = np.sort(route[:, :5], axis=1), np.sort(route[:, 5:], axis=1)

    def access(index):
        margin = np.tanh((ct[:, index] - ts[:, index]) / 900)
        return (
            side[:, None]
            * np.c_[
                margin.max(1), margin.min(1), np.exp(-ts[:, index].min(1) / 900), np.exp(-ct[:, index].min(1) / 900)
            ]
        )

    nearest = np.c_[phase, access(0)]
    backup = np.c_[nearest, access(1)]
    status = np.c_[backup, held, drop, side * held, side * drop]
    alt = (carrier[:, None] + np.arange(1, 6)) % 5
    other = alt[q, live[q[:, None], alt].argmax(1)]
    assert (other[held] != carrier[held]).all()

    def objective(b):
        center = b.argmin(1)
        signed = side * known
        closeness = np.exp(-b.min(1) / 900)
        margin = np.tanh((ct[q, 0, center] - b[q, center]) / 900)
        support = np.exp(-ts[q, 1, center] / 900)
        return np.c_[status, signed * closeness, signed * margin, signed * support, signed * pressure * closeness]

    bank = dict(
        relative=relative,
        phase=phase,
        nearest=nearest,
        backup=backup,
        status=status,
        bomb=objective(dist[:, 10]),
        wrong=objective(np.where(held[:, None], dist[q, other], dist[:, 10])),
    )
    target = 0.998 * win + 0.001
    scores = {}
    for name, z in bank.items():
        baseline = expit((z * model(z, target, q)[fold]).sum(1))
        co = model(np.c_[z, truth.sum(2)], target, q)[fold]
        raw = (z * co[:, :-4]).sum(1)
        delta = expit(raw[:, None] + co[:, -4:]) - expit(raw)[:, None]
        p = expit(raw) + (delta * rich.sum(2)).sum(1)
        scores[name] = np.c_[(baseline - win) ** 2, (p - win) ** 2]
        for group, mask in dict(
            all=use, held=use & held, ground=use & drop, unknown=use & ~known & ~planted, planted=use & planted
        ).items():
            calls.append(
                dict(
                    split=split,
                    model=name,
                    group=group,
                    reads=mask.sum(),
                    actual=win[mask].sum(),
                    direct=baseline[mask].sum(),
                    integrated=p[mask].sum(),
                )
            )
    tests = [
        ("nearest", "phase"),
        ("backup", "nearest"),
        ("status", "backup"),
        ("bomb", "status"),
        ("bomb", "wrong"),
        ("bomb", "phase"),
        ("bomb", "relative"),
    ]
    for scope, mask in dict(all=use, held=use & held).items():
        compare(rows, d, r, mask, 64, scope, split, scores, tests, ["direct", "integrated"])
    print(split, calls[-10:-5], flush=True)


if __name__ == "__main__":
    main(
        partial(
            study, analysis=partial(evaluate, extension=partial(assign, extension=audit)), prefix="worldopenerbomb16"
        )
    )
