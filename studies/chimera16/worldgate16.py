"""Test route separation and defender assignment at forecast time. Development spectator only."""

import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from worldfirstcal16 import OUT, evaluate, main, report
from worldsiteaccess16 import distances, features, graph, sites


def coverage(points, paths, destinations, ct, alive, weights):
    x = points[destinations]
    spread = np.linalg.norm(x[:, 0] - x[:, 1], axis=1)
    split = weights[:, 1] * (1 - np.exp(-spread / 400))
    reach = np.exp(-paths[ct[:, None, :], destinations[:, :, None]] / 600) * alive[:, None, :]
    nearest = reach.max(2)
    same = np.min(reach, axis=1).max(1)
    assignment = np.minimum(reach[:, 0, :, None], reach[:, 1, None, :])
    assignment[:, np.arange(5), np.arange(5)] = 0
    distinct = assignment.max((1, 2))
    assert np.all(distinct <= nearest.min(1))
    return np.c_[split, nearest * weights, same * weights[:, 1], distinct * weights[:, 1], distinct * split]


def design(frame, now):
    route, _ = distances(frame, now)
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    home = route[:, :5].max(1).argmax(1)
    out = np.zeros((len(frame), 2, 2, 6))
    for name, ix in frame.groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{name}.json")
        err, node = tree.query(now[ix, :, :3])
        live = (now[ix, :, 5] > 0) & (err < 180)
        nodes, ct = np.unique(node[:, 5:].ravel(), return_inverse=True)
        ct = ct.reshape(-1, 5)
        paths = dijkstra(adj, indices=nodes)
        row = np.arange(len(ix))[:, None]
        for j, roots in enumerate(sites(name, tree.data, info["de_" + name])):
            d, pred, _ = dijkstra(adj.T, indices=roots, min_only=True, return_predecessors=True)
            v = route[ix, :5, j]
            slots = np.argsort(-v, axis=1)[:, :2]
            current = node[row, slots]
            valid = live[row, slots] & np.isfinite(d[current])
            weights = v[row, slots] * valid
            weights[:, 1] *= valid[:, 0]
            gate = current.copy()
            for _ in range(len(d)):
                advance = valid & (d[gate] > 300)
                if not advance.any():
                    break
                nxt = pred[gate[advance]]
                assert (nxt >= 0).all()
                gate[advance] = nxt
            assert (d[gate[valid]] <= 300).all()
            for h, dest in enumerate((gate, current)):
                out[ix, home[ix] ^ j, h] = coverage(tree.data, paths, dest, ct, live[:, 5:], weights)
        del paths
    gate, local = out.transpose(2, 0, 1, 3)
    print("preferred distinct nodes", (gate[:, 0, 0] > 0).sum(), flush=True)

    def flat(x):
        return x.reshape(len(frame), -1)

    return route, dict(
        spread=gate[:, :, 0], single=flat(gate[:, :, :4]), gates=flat(gate), local=flat(local), both=flat(out)
    )


def compare(
    rows, first, route, inputs, split, fold, series, z, g, a, target, solo, p, flags, state, mix, pred, win, hp, number
):
    sign = 2 * state[:, 1] - 1
    base = np.c_[state, np.log(number[0]), np.log(number[1])]
    pressure = np.c_[base, first, first * sign, np.column_stack(features(route)) * sign[:, None]]
    bank = dict(
        base=base, pressure=pressure, **{name: np.c_[pressure, sign[:, None] * x] for name, x in inputs.items()}
    )
    bank["assignment_only"] = np.c_[pressure, sign[:, None] * inputs["gates"][:, [4, 5, 10, 11]]]
    refs = dict(
        spread="pressure", single="spread", gates="single", assignment_only="pressure", local="pressure", both="local"
    )
    report(rows, first, state[:, 1], split, fold, series, p, flags, target, mix, win, bank, refs)


def run(frame, k, stop, g, a, truth, models, now, age):
    first = frame.trigger_tick.eq(frame.groupby(["series", "demo", "round"]).trigger_tick.transform("min")).to_numpy()
    rows = []
    route, inputs = design(frame, now)
    evaluate(frame, k, stop, g, a, truth, models, now, age, audit=partial(compare, rows, first, route, inputs))
    pd.DataFrame(rows).to_csv(OUT / "worldgate16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=run, with_state=True)
