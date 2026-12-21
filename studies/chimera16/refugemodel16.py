"""Estimate the next two seconds and round from 0.5s after first injury.

Direct controls include movement and aim before and after the injury.
Add static line status, then histories, frozen endpoint and coasting probes.
Test a sequential route to round win by marginalizing the four possible
damage outcomes between these two players. All branches train in-fold.
"""

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from competition16 import degrees
from history16 import OUT, development, load_forecasts
from pressmatch16 import compare
from refugefight16 import risk
from refugegrid16 import read
from refugeline16 import actors, lines
from volleyfirst16 import folds


def features(z, f, t):
    ix = t["ix"]
    k = t["k"]
    x = z["x"][ix, k]
    pre = np.flatnonzero(z["off"] == -1)[0]
    lag = np.flatnonzero(z["off"] == -16)[0]
    a, b = (v[ix] for v in actors(z))
    i, j = z["i"][ix], z["j"][ix]
    u = np.arange(len(ix))
    alive = x[:, :, 5] > 0
    own = np.arange(10) // 5 == j[:, None] // 5

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    delta = a[:, k, :3] - b[:, k, :3]
    dist = norm(delta)
    cols = [
        j < 5,
        (z["tick"][ix] - z["start"][ix]) / 6400,
        z["dmg"][ix] / 100,
        dist / 1000,
        np.exp(-dist / 600),
        abs(delta[:, 2]) / 128,
        x[:, :, 13].max(1),
    ]
    angle = degrees(x)
    old = degrees(z["x"][ix, pre])
    for v, p, q, side in [(a, i, j, ~own), (b, j, i, own)]:
        team = alive & side
        cols.extend([team.sum(1), (team * x[:, :, 5]).sum(1) / 100, (team * x[:, :, 7]).sum(1) / 5000])
        active = v[:, k]
        cols.extend(
            [
                active[:, 5] / 100,
                active[:, 6] / 100,
                active[:, 7] / 5000,
                active[:, 8] == 0,
                active[:, 9],
                active[:, 10],
                active[:, 11],
                active[:, 14] > 0,
            ]
        )
        for ang in [angle, old]:
            err = ang[u, p, q]
            cols.extend([np.exp(-err / 5), np.exp(-err / 30)])
        for s, e in [(lag, pre), (pre, k), (k - 1, k)]:
            movement = v[:, e, :3] - v[:, s, :3]
            cols.extend([norm(movement) / 50, (movement * delta).sum(1) / dist.clip(min=1) / 50])
        to = x[u, q, :3][:, None] - x[:, :, :3]
        allies = team & (np.arange(10) != p[:, None])
        cols.extend([(np.exp(-norm(to) / 700) * allies).max(1), (np.exp(-angle[u, :, q] / 10) * allies).max(1)])
    moves = np.stack(cols, axis=1).astype(float)
    g = [v[ix, k] for v in [f["forward"], f["back"]]]
    current = np.column_stack([moves, *[v / 4 for v in g], *[v > 0 for v in g]])
    history = [
        (f["forward"][ix, pre:k] > 0).mean(1),
        f["forward"][ix, pre] / 4,
        f["free"][ix, k],
        f["coast"][ix, k] / 4,
    ]
    history.extend([f[name][ix, k] / 4 for name in ["body", "gun"]])
    full = np.column_stack([current, *history, *[t["state"] == j for j in range(1, 5)]])
    return dict(moves=moves, line=current, full=full)


def forecast(x, y, a, b):
    return fitlog(x[a], y[a], 0.08).predict_proba(x[b])[:, 1]


def joint(x, y, a, b, p):
    # Learn whether there is a return hit conditional on a repeat.
    # The ordering factors a joint distribution. It is not a time order.
    w = len(p)
    truth = y["repeat"].astype(int) * 2 + y["reply"]
    reply = fitlog(np.c_[x[a], 3 * y["repeat"][a]], y["reply"][a], 0.08)
    cond = fitlog(np.c_[x[a], 3 * np.eye(4)[truth[a]]], y["win"][a], 0.08)
    value = np.zeros(w)
    total = np.zeros(w)
    for i, mass in enumerate([1 - p, p]):
        q = reply.predict_proba(np.c_[x[b], np.full(w, 3 * i)])[:, 1]
        for j, u in enumerate([1 - q, q]):
            v = np.broadcast_to(3 * np.eye(4)[2 * i + j], (w, 4))
            value += mass * u * cond.predict_proba(np.c_[x[b], v])[:, 1]
            total += mass * u
    np.testing.assert_allclose(total, 1)
    return value


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    z = read()
    f = lines()
    t = risk(z, f, 32)
    ix = t["ix"]
    r = z["r"][ix]
    design = features(z, f, t)
    y = dict(
        repeat=t["repeat"] <= 128,
        reply=t["reply"] <= 128,
        win=d.win.to_numpy()[r] == (z["j"][ix] < 5),
        contact=t["contact"] <= 128,
    )
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        out = {}
        for task, target in y.items():
            sub = (t["state"] > 0) if task == "contact" else (r >= 0)
            test = use & sub
            raw = {name: np.full(len(r), np.nan) for name in design}
            if task == "win":
                raw["branch"] = np.full(len(r), np.nan)
            for a, b in groups:
                a = a & sub
                b = b & sub
                if not b.any():
                    continue
                assert not np.isfinite(raw["moves"][b]).any()
                for name, x in design.items():
                    raw[name][b] = forecast(x, target, a, b)
                if task == "win":
                    raw["branch"][b] = joint(design["full"], y, a, b, out["repeat_full"][b])
            for name, p in raw.items():
                np.testing.assert_array_equal(np.isfinite(p), test)
                out[task + "_" + name] = p
            for base, model in [("moves", "line"), ("moves", "full"), ("line", "full"), ("full", "branch")]:
                if model not in raw:
                    continue
                row = compare(
                    d.iloc[r[test]], target[test], raw[base][test], raw[model][test], np.ones(test.sum()) / test.sum()
                )
                rows.append(dict(split=split, task=task, ref=base, model=model, rate=target[test].mean(), **row))
                print(
                    split,
                    task,
                    base,
                    model,
                    *[round(row[k], 6) for k in ["base", "brier", "gain", "series_low", "series_high"]],
                    flush=True,
                )
        if split == "strict":
            np.savez(OUT / "refugemodel-local.npz", ix=ix, r=r, **out)
    pd.DataFrame(rows).to_csv(OUT / "refugemodel.csv", index=False)


if __name__ == "__main__":
    main()
