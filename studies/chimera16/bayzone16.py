"""Local presence given survival and a sampled endpoint, development only.

Estimate each living player's chance of finishing within 900 route units
of the focus site, conditional on survival AND a sample five seconds
later. Unlike tidezone, do not ask the player fit to learn the shared
effect of a round ending. Forecast that possibility separately.

Within each refit use the training distribution of survivor counts to
estimate the Brier-optimal mixture between independent arrivals and
a shared threshold. Training predictions in this step are in-sample,
with the original exclusions maintained. Controls retain all player
marginals, changing dependence only. Training labels are never used to
choose a held roster or team outcome. Spectator research only.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import data
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from strandfit16 import SPLITS
from tideroster16 import independent
from tidezone16 import design, labels
from tidezone16 import path as prior
from volleyfirst16 import folds


def path(s):
    return OUT / f"bayzone-{s}-local.npz"


def around(g, h, q, k):
    r = g["r"]
    loc = h[r, -1, :, :3]
    old = h[r, -3, :, :3]
    live = g["live"]
    route = g["route"][:, 0]
    clock = g["clock"]
    c = g["carrier"]
    idx = np.arange(len(r))
    distance = np.linalg.norm(loc[:, :, None] - loc[:, None, :], axis=3)
    prev = np.linalg.norm(old[:, :, None] - old[:, None, :], axis=3)
    near = np.exp(-distance / 520) * live[:, None]
    slot = np.arange(10)
    ally = (slot[:, None] // 5 == slot // 5) & ~np.eye(10, dtype=bool)
    foe = slot[:, None] // 5 != slot // 5
    support = near * ally
    threat = near * foe
    carrier = c.argmax(1)
    close = np.exp(-route / 950) * live
    b = close[idx, carrier] * c.any(1)
    own = route[q, k]
    radial = expit((900 - own) / 225)
    mid = np.exp(-abs(own - 900) / 500)
    side = k // 5
    edge = support[q, k]
    opponent = threat[q, k]
    push = g["step"][:, 0, -1]
    size = live.reshape(-1, 2, 5).sum(2)
    wide = np.c_[clock <= 10, clock <= 20, clock <= 35, clock >= 85, clock >= 100, size[:, 0] <= 2, size[:, 1] <= 2]
    state = np.c_[
        wide[q],
        b[q],
        support[q, k, carrier[q]] * c[q].any(1),
        opponent.max(1),
        edge.max(1),
        edge.sum(1),
        (opponent * close[q]).sum(1),
        (edge * close[q]).sum(1),
        (opponent * (distance[q, k] < 900)).sum(1),
    ]

    def terms(v):
        return np.c_[v, v * radial[:, None], v * mid[:, None], v * side[:, None]]

    def travel(j, old=False):
        sign = g["step"][q, 0, 0 if old else -1, j]
        view = g["align"][q, 0, j, 2 if old else 0]
        velocity = g["stride"][q, -3 if old else -1, j]
        x = np.c_[sign, velocity, view, sign * view, velocity * view, sign * velocity]
        return np.c_[
            x * mid[:, None],
            x * (side * mid)[:, None],
            x * (clock[q, None] <= 20),
            x * (own[:, None] < 600),
            x * edge.max(1)[:, None],
            x * opponent.max(1)[:, None],
        ]

    def context(old):
        s = 0 if old else 1
        move = g["step"][:, 0, s]
        face = g["align"][:, 0, :, 2 if old else 0]
        cue = g["signals"][:, s]
        v = np.c_[
            (edge * move[q]).sum(1),
            (opponent * move[q]).sum(1),
            (edge * face[q]).sum(1),
            (edge * (move[q] - push[q, k, None]) ** 2).sum(1),
            (edge * close[q] * move[q]).sum(1),
            move[q, carrier[q]] * c[q].any(1),
            np.einsum("ij,ijk->ik", edge, cue[q]),
            np.einsum("ij,ijk->ik", opponent, cue[q]),
        ]
        return terms(v)

    relative = (prev[q, k] - distance[q, k]).clip(-250, 250) / 250
    base = np.c_[terms(state), terms(np.c_[(relative * edge).sum(1), (relative * opponent).sum(1)]), travel(k)]
    # Use only information from currently living players at the same pause.
    return base, context(False), context(True)


def team(g, h):
    r = g["r"]
    live = g["live"].reshape(-1, 2, 5)
    d = g["route"][:, 0].reshape(-1, 2, 5)
    v = h[r, -1, :, :3].reshape(-1, 2, 5, 3)
    dist = np.linalg.norm(v[:, :, :, None] - v[:, :, None, :], axis=-1)
    weight = live * np.exp(-abs(d - 900) / 650)
    pair = weight[:, :, :, None] * weight[:, :, None, :] * np.triu(np.ones((5, 5)), 1)
    z = pair.sum((2, 3)).clip(min=0.05)

    def average(x):
        return (pair * x).sum((2, 3)) / z

    clock = g["clock"]
    size = live.sum(2)
    a, b = np.indices(size.shape)
    contact = average(np.exp(-dist / 600))
    phase = np.stack(
        [
            np.ones_like(b),
            b,
            np.broadcast_to((clock <= 10)[:, None], size.shape),
            np.broadcast_to((clock < 30)[:, None], size.shape),
            np.broadcast_to((clock >= 90)[:, None], size.shape),
            size / 5,
            size[:, ::-1] / 5,
            weight.sum(2) / 3,
            (live & (d <= 900)).sum(2) / 3,
            contact,
            contact * b,
            np.broadcast_to(g["confidence"][:, None], size.shape),
        ],
        2,
    )

    def action(prior=False, wrong=False):
        j = g["peer"] if wrong else np.broadcast_to(np.arange(10), g["live"].shape)
        k = np.arange(len(r))[:, None]
        push = g["step"][k, 0, 0 if prior else -1, j].reshape(-1, 2, 5)
        aim = g["align"][k, 0, j, 2 if prior else 0].reshape(-1, 2, 5)
        cue = g["signals"][k, 0 if prior else 1, j].reshape(-1, 2, 5, 6)

        def shared(y):
            return average(y[:, :, :, None] * y[:, :, None, :])

        common = np.stack(
            [
                shared(push),
                shared(aim),
                shared(push > 0.4),
                shared(push < -0.25),
                shared(abs(push)),
                shared(abs(aim)),
                *(shared(cue[:, :, :, m] > 0) for m in range(6)),
            ],
            2,
        )
        return np.concatenate([phase, common, (weight[:, :, :, None] * cue).sum(2) / 3], 2)

    return dict(flat=phase[:, :, :1], phase=phase, learn=action(), lag=action(True), wrong=action(False, True))


def dependence(t, y, fit, features, a, b):
    train = np.flatnonzero(a & (t["after"] >= 0))
    p = (fit[train] * t["survives"][train]).reshape(-1, 5)
    base = independent(p)
    tied = -np.diff(np.sort(p, axis=1)[:, ::-1], axis=1, prepend=1.0, append=0.0)
    delta = tied - base
    goal = np.eye(6)[y[train].reshape(-1, 5).sum(1)]
    val = (delta * (goal - base)).sum(1)
    mass = (delta * delta).sum(1)
    ret = {}
    for key, x in features.items():
        u = x[train].reshape(len(p), -1)
        reg = np.eye(u.shape[1]) * 14
        reg[0, 0] = 0.05
        beta = np.linalg.solve(u.T @ (u * mass[:, None]) + reg, u.T @ val)
        ret[key] = (x[b] @ beta).clip(0, 1)
    return ret


def build(s):
    d, h = development()[:2]
    g, t = data()
    y, now, dead = labels(g, t)
    r = g["r"]
    q, k, z, cols = design(g)
    base = z[:, cols["full"]]
    del z
    extra, ally, past = around(g, h, q, k)
    features = team(g, h)
    m = base.shape[1]
    j = m + extra.shape[1]
    n = j + ally.shape[1]
    x = np.ascontiguousarray(np.c_[base, extra, ally, past])
    del extra, base, ally, past
    forms = dict(simple=np.arange(m), own=np.arange(j), full=np.arange(n), stale=np.r_[0:j, n : x.shape[1]])
    use, groups = folds(d, r, len(load_forecasts()[0]), s)
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, who, code = np.unique(demo, return_index=True, return_inverse=True)
    good = t["survives"][q, k]
    blocks = [np.flatnonzero((code[q] == i) & good) for i in range(len(who))]
    gram = np.stack([x[p].T @ x[p] for p in blocks])
    goal = np.stack([x[p].T @ y[q[p], k[p]] for p in blocks])
    preds = {key: np.zeros(y.shape) for key in forms}
    mix = {key: np.zeros((len(y), 2)) for key in features}
    seen = np.zeros(len(y), bool)
    for part, (a, b) in enumerate(groups):
        assert not (a & b).any() and not seen[b].any()
        seen[b] = True
        tr = a[who]
        np.testing.assert_array_equal(tr[code], a)
        A = gram[tr].sum(0)
        v = goal[tr].sum(0)
        test = np.flatnonzero(b[q])
        for key, ix in forms.items():
            reg = 12 * np.eye(len(ix))
            reg[0, 0] = 0
            coef = np.linalg.solve(A[np.ix_(ix, ix)] + reg, v[ix])
            p = preds[key]
            if key == "full":
                fitted = np.zeros_like(p)
                fitted[q, k] = (x[:, :n] @ coef).clip(0, 1)
                p[b] = fitted[b]
                for name, pred in dependence(t, y, fitted, features, a, b).items():
                    mix[name][b] = pred
            else:
                p[q[test], k[test]] = (x[np.ix_(test, ix)] @ coef).clip(0, 1)
        if part % 20 == 0:
            print(s, part, flush=True)
    np.testing.assert_array_equal(seen, use)
    np.savez(path(s), r=r[use], **{key: p[use] for key, p in {**preds, **mix}.items()})


def score():
    d = development()[0]
    g, t = data()
    area, now, _ = labels(g, t)
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as f:
            z = dict(f)
        r = z["r"]
        ix = np.searchsorted(g["r"], r)
        with np.load(prior(s)) as f:
            np.testing.assert_array_equal(r, f["r"])
            z["old"] = f["full"]
        for scope, ok in dict(all=r >= 0, start=g["clock"][ix] == 10, late=g["clock"][ix] >= 70).items():
            i, k = np.where(t["survives"][ix] & ok[:, None])
            y = area[ix[i], k]
            frame = d.iloc[r[i]]
            w = np.full(len(frame), 1 / len(frame))
            for key in ["old", "simple", "own", "stale"]:
                a = (z[key][i, k] - y) ** 2
                b = (z["full"][i, k] - y) ** 2
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        ref=key,
                        n=len(i),
                        base=w @ a,
                        brier=w @ b,
                        gain=w @ (a - b),
                        T=z["learn"][ok, 0].mean(),
                        CT=z["learn"][ok, 1].mean(),
                        flat=z["flat"][ok].mean(),
                        **compare(frame, a - b, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bayzone.csv", index=False)
    print(df.query("split=='strict'").iloc[:, :10].round(6).to_string(index=False))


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
