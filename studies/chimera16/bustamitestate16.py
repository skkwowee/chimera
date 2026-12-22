"""Bustamite. Does the full-roster forecast survive stronger baselines?

Fit shooter-side win given the same roster, then add elapsed time,
plant status and time since plant, conditioning on side. Add spatial
support from nearest live ally, isolation and relative equipment.
The last extension adds the aligned current two-way camera graph,
without using projected lines. Compare a logistic direct model with
its conditional version integrated over one-second casualty margins.
Use a common GPU casualty distribution across comparisons. Estimate
the shot at the demo clock. Earlier poses and demo information are
spectator proxies only. Development, overlapping readings.
"""

import numpy as np
import pandas as pd
from bustamiteprice16 import FILE, FOCAL, development, e, g, law, m
from bustamiterays16 import FILE as RAYS
from history16 import DEST


def designs(d, z):
    r, t, u = z["r"], z["t"], z["u"]
    meta = d.iloc[r].reset_index(drop=True)
    elapsed = np.zeros(len(t))
    plant = np.zeros(len(t))
    for (series, demo), ix in meta.groupby(["series", "demo"]).indices.items():
        n = meta["round"].to_numpy()[ix] - 1
        with np.load(m.OUT / "smokecenters_local" / f"{series}_{demo}.npz") as f:
            elapsed[ix] = t[ix] - f["rounds"][n, 0]
        plant[ix] = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")[n, 0]
    planted = elapsed >= plant
    since = np.where(planted, elapsed - plant, 0) / 64
    elapsed = elapsed / 64
    assert (elapsed >= 0).all()
    side = np.where(u < 5, 1, -1)
    base = np.c_[z["core"], z["margin"]]
    timing = np.c_[elapsed, planted, since, np.maximum(elapsed - 80, 0) * ~planted, since.clip(20) - 20]
    clock = np.c_[base, timing, timing * side[:, None]]
    with np.load(RAYS) as f:
        ix = np.searchsorted((10 * f["r"] + f["u"]) * 10**7 + f["t"], (10 * r + u) * 10**7 + t)
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k][ix])
        pose = f["pose"][ix]
        v = f["rays"][ix, :, :, 0]
        screen = v[:, :, :, 1] & v[:, :, :, 2] & (pose[:, :, 14, None] <= 0)
    live = z["live"]
    own = np.arange(10) // 5 == u[:, None] // 5
    same = np.arange(10)[:, None] // 5 == np.arange(10)[None, :] // 5
    loc = pose[:, :, :3]
    dist = np.linalg.norm(loc[:, :, None] - loc[:, None], axis=3)
    peers = live[:, None, :] & same & ~np.eye(10, dtype=bool)
    nearest = np.where(peers, dist, np.inf).min(2)
    threat = np.where(live[:, None, :] & ~same, dist, np.inf).min(2)
    mutual = screen & screen.transpose(0, 2, 1)
    team = []
    graph = []
    for a in (own, ~own):
        mask = live & a
        combat = (0.5 + 0.5 * pose[:, :, 5] / 100) * (0.4 + 0.6 * (pose[:, :, 7] / 4500).clip(0, 1))
        for x in (np.exp(-nearest / 600), nearest > 900, threat < nearest, combat, pose[:, :, 5] < 35):
            team.append((x * mask).sum(1))
        for x in (screen.any(2), screen.any(1), mutual.any(2), screen.sum(1) > 1, screen.any(1) & ~screen.any(2)):
            graph.append((x * mask).sum(1))
    geo = np.column_stack([clock, *team])
    print("planted", planted.sum(), "readings", len(u), flush=True)
    return dict(base=base, clock=clock, geo=geo, graph=np.column_stack([geo, *graph]))


def predict(core, win, delta, mass, cv):
    a = np.empty(len(win))
    b = np.empty(len(win))
    for tr, te in zip(*cv, strict=True):
        x, st = m.transform(core, tr)
        query = st(core[te])
        direct = m.logistic(x, win[tr], penalty=120)
        weights = m.logistic(np.c_[x, delta[tr] * 4], win[tr], penalty=120)
        a[te] = m.expit(query @ direct)
        curve = m.expit((query @ weights[:-1])[:, None] + 4 * weights[-1] * np.arange(-5, 6))
        b[te] = (curve * mass[te]).sum(1)
    assert np.isfinite(a + b).all()
    return a, b


def main():
    with np.load(FILE) as f:
        z = dict(f)
    with np.load(FOCAL) as f:
        net = dict(f)
    d = development()[0]
    r = z["r"]
    frame = d.iloc[r].reset_index(drop=True)
    rows = []
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    delta = ((1 - 2 * ally.astype(int)) * z["labels"][:, :, 3]).sum(1)
    win = z["win"].astype(float)
    variants = designs(d, z)
    first = e.first_crossing(z, np.ones(len(r)), 0)
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        mass = law(z[split + "_stride"][:, 3:40:4].astype(float), ally)
        pred = {}
        for key, x in variants.items():
            pred[key], pred[key + "_linked"] = predict(x, win, delta, mass, cv)
            pred[key + "_blend"] = (pred[key + "_linked"] + net[split + "_real"]) / 2
        print(split, {k: round(((v - win) ** 2).mean().item(), 7) for k, v in pred.items()}, flush=True)
        for scope, i in (("all", np.arange(len(r))), ("first", first)):
            comparisons = [(k, k + "_linked") for k in variants] + [
                (a + s, b + s)
                for a, b in (("base", "clock"), ("clock", "geo"), ("geo", "graph"), ("base", "graph"))
                for s in ("", "_linked", "_blend")
            ]
            for a, b in comparisons:
                errors = [(pred[k][i, None] - win[i, None]) ** 2 for k in (a, b)]
                g.summarize(rows, frame.iloc[i], "round", split, scope, a + "_vs_" + b, ["win"], *errors)
    pd.DataFrame(rows).to_csv(m.OUT / "bustamitestate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
