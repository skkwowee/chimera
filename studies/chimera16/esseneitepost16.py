"""Esseneite. Did a surviving opponent already hurt the killer?

Separate forecast at the actual death tick. Use the latest
quarter-second pause per victim, requiring the killer and at least
one enemy still alive at the kill. Subtract damage events through
that tick from earlier health. Compare the source of damage while
keeping sight and equipment at the earlier pause. Development only.
"""

import numpy as np
import pandas as pd
from arfvedsonitechain16 import records, window
from esseneitescore16 import OPP, OUT, assess_one, development, local, outcome, read, support
from ferberiteprice16 import expit, groups, logistic, standard


def sample(z):
    d, code, who, lag, reply = outcome(z)
    _, _, gun, _, end = records(z)
    m = z["dt"] == 16
    u, i, j = np.where(d & m[:, None, None])
    k = OPP[i, j]
    dt = lag[u, i, j]
    slots = local(z)
    by = slots[u, k]
    vic = slots[u, i]
    r = z["r"][u]
    tk = z["tick"][u] + dt
    last = np.lexsort((-z["tick"][u], vic, r))
    choose = last[np.unique(r[last] * 10 + vic[last], return_index=True)[1]]
    hp = z["state"][u, by, 5]
    alive = (z["state"][u[:, None], slots[u], 5] > 0) & (end[u] > dt[:, None])
    friend = np.arange(10) // 5 == i[:, None] // 5
    have = (alive & friend).sum(1)
    foes = (alive & ~friend).sum(1)
    ok = (have > 0) & (end[u, k] > dt)
    use = np.zeros(len(r), bool)
    use[choose] = True
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], r, z["tick"][u], 96)
    _, t, o, v, g, kind, h = e.T
    valid = (t <= tk[a]) & (v == by[a]) & (kind == 0) & (h > 0)
    hurt = np.zeros(len(u))
    np.add.at(hurt, a[valid], h[valid])
    step = np.arange(5) + 5 * (i[:, None] // 5)
    ally = (gun[u[:, None], step, k[:, None] % 5] <= dt[:, None]) & (step != i[:, None])
    recent = (ally & alive[np.arange(len(u))[:, None], step]).any(1)
    actor = who[u, i, j]
    resp = (actor > 0) & ((actor - 1) % 6 != 5)
    match = resp & ally[np.arange(len(i)), ((actor - 1) % 6).clip(0, 4)]
    state = code[u, i, j]
    own = state & 2 > 0
    other = state >= 4
    np.testing.assert_array_equal(ally.any(1), other)
    a = support(z, m)
    idx = m.cumsum()[u] - 1
    cover = a["ready"][idx, i, j].any(1)
    future = a["pending"][idx, i, j].any(1)
    same = a["threat"][idx, i, j]
    start = np.c_[
        dt / 64,
        by < 5,
        hp / 100,
        have,
        foes,
        have - foes,
        have == 1,
        foes == 1,
        cover,
        future,
        same,
        z["state"][u, by, 7] / 4500,
    ]
    now = (hp - hurt).clip(1, 100)
    health = np.c_[start, hurt > 0, hurt / 100, now / 100, now <= 25, now <= 50]
    split = np.c_[health, own, other]
    x = dict(start=start, health=health, split=split, alive=np.c_[split, recent])
    win = np.where(k >= 5, z["win"][u], 1 - z["win"][u])
    out = dict(
        r=r,
        tick=tk,
        by=by,
        victim=vic,
        delay=dt,
        lead=reply[u, i, j] - dt,
        trade=resp,
        win=win,
        match=match,
        other=other,
        recent=recent,
        own=own,
        injured=now <= 50,
        cover=cover,
    )
    idx = np.flatnonzero(ok & use)
    idx = idx[np.lexsort((vic[idx], tk[idx], r[idx]))]
    return {k: v[idx] for k, v in x.items()}, {k: v[idx] for k, v in out.items()}


def fit(d, x, a):
    fr = d.iloc[a["r"]].reset_index(drop=True)
    for s, cv in groups(d, dict(r=a["r"], frame=fr)):
        pred = {}
        for name, v in x.items():
            p = np.zeros((len(fr), 2))
            for tr, te in zip(*cv, strict=True):
                assert not (tr & te).any()
                g = standard(v, tr)
                for j, task in enumerate(("trade", "win")):
                    p[te, j] = expit(g[te] @ logistic(g[tr], a[task][tr].astype(float), penalty=90))
            pred[name] = p
        yield s, fr, pred


def main():
    x, a = sample(read())
    rows = []
    tags = dict(
        all=np.ones(len(a["r"]), bool),
        other=a["other"],
        recent=a["recent"],
        victim=a["own"] & ~a["other"],
        none=~a["own"] & ~a["other"],
        low=a["injured"],
        covered=a["cover"],
    )
    for tag, h in tags.items():
        print(tag, h.sum(), a["trade"][h].sum(), a["match"][h].sum(), a["win"][h].mean(), flush=True)
        rows.append(
            dict(
                scope="observed",
                task=tag,
                n=h.sum(),
                trades=a["trade"][h].sum(),
                matches=a["match"][h].sum(),
                win=a["win"][h].mean(),
            )
        )
    for s, fr, p in fit(development()[0], x, a):
        for tag, h in tags.items():
            for j, task in enumerate(("trade", "win")):
                v = {k: t[:, j] for k, t in p.items()}
                assess_one(rows, a, fr, s, h, tag, task, a[task].astype(float), v, "alive")
    pd.DataFrame(rows).to_csv(OUT / "esseneitepost.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
