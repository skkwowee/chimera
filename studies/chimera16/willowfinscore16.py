"""Willowfin held development scoring. Average eligible slots per clock.

A player is outside when alive at impact and neither party in the
original damage event. Retain every clock. Null absorbs earlier and
absent cases in delayed scores. Log score here is for the full 21-way
forecast of first personal lethal contact, including early events.
Shoot first covers the next 32 ticks. After describes a first personal
gun kill followed by survival, other death or trade, with a null state.
Primary is strict outside late vs direct. All comparisons are paired
by clock, with 5000 fixed-forecast resamples of entire series. The
repeated tests and refits share data. No reserve scores.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from willowfinnet16 import BANK, EARLY, FILE, MAIN, SPLITS, TEST, code, path, targets


def read(t, s, key):
    with np.load(path(s, key)) as f:
        for k in ("r", "e"):
            np.testing.assert_array_equal(f[k], t[k])
        p = f["pred"].astype(float)
    q = p[:, :-1].reshape(len(p), 10, 54)
    return dict(
        gun=q[:, :, :21],
        hp=q[:, :, 21:42],
        turn=q[:, :, 42:45],
        after=q[:, :, 45:49],
        simple=q[:, :, 49:53],
        death=q[:, :, 53],
        win=p[:, -1],
    )


def late(p):
    return np.concatenate([p[..., 10:20], p[..., :10].sum(-1, keepdims=True) + p[..., 20:]], -1)


def outside(t):
    return t["live"] & ~t["roles"][:, :, :2].any(-1)


def observed(t, b, h):
    gun = code(b["role"], b["lag"])
    hp = code(b["actor"], b["touch"])
    end = np.where((b["role"] >= 5) & (b["role"] < 10), b["fate"], 3)
    return dict(
        gun=gun,
        hp=hp,
        turn=targets(t, h, True)[..., 0],
        after=end,
        death=t["dt"] <= 128,
        late=np.where(gun >= 10, gun - 10, 10),
        later=np.where(hp >= 10, hp - 10, 10),
        trade=end == 2,
    )


def grade(t, y, q):
    def loss(p, k):
        return ((np.eye(p.shape[-1])[y[k]] - p) ** 2).sum(-1)

    ans = {k: loss(q[k], k) for k in ("gun", "hp", "turn", "after")}
    risk = late(q["gun"])
    ans.update(
        late=loss(risk, "late"),
        later=loss(late(q["hp"]), "later"),
        log=-np.log(np.take_along_axis(q["gun"], y["gun"][..., None], -1).squeeze(-1).clip(1.0e-12)),
        entry=(risk[..., 10] - (y["late"] == 10)) ** 2,
        trade=(q["after"][:, :, 2] - y["trade"]) ** 2,
        death=(q["death"] - y["death"]) ** 2,
    )

    def select(m):
        return {k: (v * m).sum(1) / m.sum(1).clip(1) for k, v in ans.items()}

    focus = t["live"] & ~outside(t)
    return dict(
        outside=select(outside(t)),
        focus=select(focus),
        all=select(t["live"]),
        episode=dict(win=(q["win"] - t["won"]) ** 2),
    )


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        b = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    y = observed(t, b, h)
    r = t["r"]
    k = np.arange(len(r))
    ids = first(r, t["clock"], -k)
    scopes = [("all", k, bootstrap(d, r)), ("first", ids, bootstrap(d, r[ids]))]
    assert outside(t).any(1).all()
    rows = []
    for s in (*SPLITS, "clean"):
        p = read(t, s, "branch")
        a = grade(t, y, p)
        for key in (*MAIN[1:], "simple") + (TEST if s == "strict" else ()):
            other = dict(p, after=p["simple"]) if key == "simple" else read(t, s, key)
            v = grade(t, y, other)
            for scope, idx, stats in scopes:
                if scope == "first" and key in TEST:
                    continue
                for group, tasks in a.items():
                    if scope == "first" and group == "focus":
                        continue
                    for task, loss in tasks.items():
                        if key == "simple" and task not in ("after", "trade"):
                            continue
                        if key == "plain" and task not in ("gun", "late", "entry", "log", "win"):
                            continue
                        ref = v[group][task]
                        rec = dict(
                            split=s,
                            scope=scope,
                            group=group,
                            task=task,
                            ref=key,
                            n=len(idx),
                            score=loss[idx].mean(),
                            base=ref[idx].mean(),
                            **stats((ref - loss)[idx]),
                        )
                        rows.append(rec)
                        if group == "outside" and task == "late" and scope == "all":
                            print(s, key, *[round(rec[i], 7) for i in ("score", "base", "low", "high")], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "willowfinscore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
