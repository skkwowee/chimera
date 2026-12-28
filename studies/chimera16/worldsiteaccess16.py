"""Forecast-time site access from current live positions. Development spectator only."""

import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from gapradar16 import graph, sites
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from worldfirstcal16 import OUT, evaluate, main, report


def distances(frame, now):
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    checks = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    route = np.zeros((len(now), 10, 2))
    line = np.zeros_like(route)
    valid = np.zeros_like(route, bool)
    for name, ix in frame.groupby("map").indices.items():
        path = folder / "navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checks[name]["sha256"]
        tree, adj = graph(path)
        pos = now[ix, :, :3]
        err, node = tree.query(pos)
        for j, roots in enumerate(sites(name, tree.data, info["de_" + name])):
            direct = cKDTree(tree.data[roots]).query(pos)[0]
            length = dijkstra(adj.T, indices=roots, min_only=True)[node]
            good = (err < 180) & np.isfinite(length)
            line[ix, :, j] = direct
            route[ix, :, j] = np.where(good, np.maximum(length, direct), direct)
            valid[ix, :, j] = good
    live = now[:, :, 5] > 0
    print("routed/total", valid[live].sum(), valid[live].size, flush=True)
    return [np.exp(-d / 900) * live[:, :, None] for d in (route, line)]


def features(v, wrong=False):
    t = np.sort(v[:, :5], axis=1)[:, ::-1, :]
    ct = np.sort(v[:, 5:], axis=1)[:, ::-1, :]
    if wrong:
        ct = ct[:, :, ::-1]
    # Order by nearest attacker. Preserve both defenders' distances to that same site.
    ix = np.arange(len(v))
    home = t[:, 0].argmax(1)

    def rank(j):
        return np.c_[t[ix, j, home], ct[ix, j, home], t[ix, j, 1 - home], ct[ix, j, 1 - home]]

    first = rank(0)
    second = rank(1)
    gap = t[:, 0] - ct[:, 0]
    weak = gap.argmax(1)
    pressure = np.c_[gap.max(1), gap.min(1), t[ix, 1, weak] - ct[ix, 1, weak], (t[:, 0] * (1 - ct[:, 0])).max(1)]
    return first, second, pressure


def compare(
    rows, first, route, line, split, fold, series, z, g, a, target, solo, p, flags, state, mix, pred, win, hp, number
):
    sign = 2 * state[:, 1] - 1
    base = np.c_[state, np.log(number[0]), np.log(number[1])]
    side = np.c_[base, first, first * sign]
    near, second, gap = features(route)

    def signed(*parts):
        return np.c_[side, np.column_stack(parts) * sign[:, None]]

    bank = dict(
        base=base,
        side=side,
        near=signed(near),
        second=signed(near, second),
        independent=signed(*(np.sort(pair[:, j::2], axis=1) for pair in (near, second) for j in range(2))),
        pressure=signed(near, second, gap),
        line=signed(*features(line)),
        wrong=signed(*features(route, True)),
        early=signed(near, second, gap, 0.25 * gap * first[:, None]),
        gap=signed(gap),
    )
    refs = dict(
        near="side",
        second="near",
        independent="second",
        pressure="second",
        wrong="pressure",
        line="pressure",
        early="pressure",
        gap="side",
    )
    report(rows, first, state[:, 1], split, fold, series, p, flags, target, mix, win, bank, refs)


def run(frame, k, stop, g, a, truth, models, now, age):
    first = frame.trigger_tick.eq(frame.groupby(["series", "demo", "round"]).trigger_tick.transform("min")).to_numpy()
    rows = []
    evaluate(frame, k, stop, g, a, truth, models, now, age, audit=partial(compare, rows, first, *distances(frame, now)))
    pd.DataFrame(rows).to_csv(OUT / "worldsiteaccess16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=run, with_state=True)
