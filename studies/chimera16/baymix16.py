"""Combine estimated team arrival dependence with all possible survivor sets.

For every roster assign zero recorded presence if either side is wiped.
At a 110-second clock the archived five-second sample is missing unless
there is a plant. Keep the earlier predicted plant probability, capped
by survival of both teams, as a proxy for sampling then. This suffices
to test sensitivity to the archive and is not a game rule. No observed
future roster or plant enters the held predictions.

The controls share the individual forecasts unless explicitly changing
the player model. The rate control holds both expected local counts fixed
but switches dependence off. Compare predictions on all clocks, recorded
endpoints and the first eligible formation pause. Development only.
"""

import argparse

import numpy as np
import pandas as pd
from bayzone16 import path as personal
from commitjoint16 import data
from commitstrict16 import compare
from history16 import OUT, development
from leanwarn16 import first
from strandfit16 import SPLITS
from tidepace16 import common
from tidepace16 import path as earlier
from tideroster16 import CONTROL, DIRECTION, STACK, L, N, R, joint, table
from tidezone16 import labels
from weavegrid16 import SETS


def path(s):
    return OUT / f"baymix-{s}-local.npz"


def gate(g, s, ix, prior):
    live = g["live"][ix].reshape(-1, 2, 5).sum(2)
    alive = (live[:, 0, None, None] > N[None, :, None]) & (live[:, 1, None, None] > N[None, None, :])
    both = (alive * prior).sum((1, 2))
    with np.load(OUT / f"braidsite-{s}-local.npz") as f:
        np.testing.assert_array_equal(g["r"][ix], f["r"])
        plant = f["pressure"][:, 3]
    scale = np.where(g["clock"][ix] >= 110, np.minimum(1, plant / both.clip(min=1e-12)), 1)
    return prior * alive * scale[:, None, None]


def build(s):
    g, t = data()
    with np.load(personal(s)) as f:
        z = dict(f)
    r = z["r"]
    ix = np.searchsorted(g["r"], r)
    with np.load(earlier(s)) as f:
        np.testing.assert_array_equal(r, f["r"])
        y = f["y"]
        past = f["half"]
    law = np.load(OUT / f"braidrate-{s}-pressure-local.npy", mmap_mode="r")
    prior = law.reshape(-1, 32, 32).transpose(0, 2, 1)
    events = gate(g, s, ix, prior)
    keep = events.sum((1, 2))
    exp = keep[:, None] - events.transpose(0, 2, 1).reshape(-1, 1024) @ SETS
    player = z["full"] * exp
    relaxed = z["full"] * (1 - law @ SETS)
    out = dict(past=past)
    coupled = np.empty((len(r), 36, 36), dtype="f")
    for j in range(0, len(r), 640):
        sl = slice(j, j + 640)
        x = z["full"][sl]
        u = events[sl]
        m = prior[sl]
        a, b = table(x[:, :5]), table(x[:, 5:])
        da, db = common(x[:, :5]) - a, common(x[:, 5:]) - b

        def save(key, p, sl=sl):
            out.setdefault(key, np.empty_like(past))[sl] = p

        for k in ("rate", "half", "flat", "phase", "learn", "wrong", "lag", "swap"):
            weight = (
                np.full((len(x), 2), 0 if k == "rate" else 0.5)
                if k in ("rate", "half")
                else z["learn"][sl, ::-1]
                if k == "swap"
                else z[k][sl]
            )
            p = a + weight[:, 0, None, None] * da
            q = b + weight[:, 1, None, None] * db
            if k == "learn":
                save("ignore", joint(p, q, m))
                v = joint(p, q, u, True)
                unit = np.eye(6)[N]
                v[:, :, 0] += (unit.T @ (m - u) @ unit).reshape(-1, 36)
                np.testing.assert_allclose(v.sum(2), (unit.T @ m @ unit).reshape(-1, 36), atol=1e-8)
                coupled[sl] = v
            val = joint(p, q, u)
            val[:, 0] += 1 - keep[sl]
            if k == "learn":
                np.testing.assert_allclose(v.sum(1), val, atol=1e-7)
            np.testing.assert_allclose(val @ np.c_[L, R], player[sl].reshape(-1, 2, 5).sum(2), atol=1e-7)
            save(k, val)
        for k in ["simple", "own", "stale"]:

            def team(a, p):
                return table(a) * (1 - p) + common(a) * p

            v = z[k][sl]
            p = team(v[:, :5], z["learn"][sl, 0, None, None])
            q = team(v[:, 5:], z["learn"][sl, 1, None, None])
            val = joint(p, q, u)
            val[:, 0] += 1 - keep[sl]
            save(k, val)
    for p in out.values():
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-7)
        assert p.min() > -1e-8
    np.savez(path(s), r=r, y=y, player=player, relaxed=relaxed, keep=keep, joint=coupled, **out)


def score():
    d = development()[0]
    g, t = data()
    y, now, _ = labels(g, t)
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as f:
            z = {k: f[k] for k in f.files if k != "joint"}
        r = z.pop("r")
        ix = np.searchsorted(g["r"], r)
        truth = np.eye(36)[z.pop("y")]
        keep = z.pop("keep")
        player = z.pop("player")
        relaxed = z.pop("relaxed")
        rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
        opening = first(~STACK[now[ix].reshape(-1, 2, 5).sum(2) @ [6, 1]], rd, g["clock"][ix])
        for scope, mask in dict(
            all=r >= 0,
            observed=t["after"][ix] >= 0,
            first=opening,
            early=g["clock"][ix] <= 20,
            late=g["clock"][ix] >= 75,
            usual=g["clock"][ix] < 110,
        ).items():
            if scope != "all" and s != "strict":
                continue
            j = np.arange(len(r))[mask]
            frame = d.iloc[r[j]]
            w = np.full(len(j), 1 / len(j))

            def record(task, k, a, b, frame=frame, w=w, j=j, scope=scope, s=s, keep=keep):
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        task=task,
                        ref=k,
                        n=len(j),
                        base=w @ a,
                        brier=w @ b,
                        gain=w @ (a - b),
                        keep=keep[j].mean(),
                        **compare(frame, a - b, w),
                    )
                )

            for task, F in dict(count=np.eye(36), side=DIRECTION, region=CONTROL, stack=STACK[:, None]).items():
                if scope != "all" and task not in ("count", "stack"):
                    continue
                err = {k: (((p[j] - truth[j]) @ F) ** 2).sum(1) for k, p in z.items()}
                for k, a in err.items():
                    if k == "learn" or (scope != "all" and k not in ("past", "half", "phase", "ignore", "rate")):
                        continue
                    record(task, k, a, err["learn"])
            obs = t["after"][ix[j]] >= 0
            record("sample", "always", (1.0 - obs) ** 2, (keep[j] - obs) ** 2)
            record("players", "ignore", ((relaxed[j] - y[ix[j]]) ** 2).sum(1), ((player[j] - y[ix[j]]) ** 2).sum(1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "baymix.csv", index=False)
    print(
        df.query("split=='strict' and scope=='all' and task=='count'")[
            ["ref", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--score", action="store_true")
    opt = a.parse_args()
    if not opt.score:
        for s in [opt.split] if opt.split else SPLITS:
            build(s)
    if not opt.split:
        score()
