"""Integrate first-hit and survival distributions before evaluating.

The first 200 outcomes correspond to 50 possible directions and four
survival states per pair. A final no-hit outcome retains the original
mass. Score all preplant clocks, including short rounds and no contact.
Report the team favored by the pair's net survival separately from the
team winning the round. Neither requires attribution of a kill.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from costgrid16 import read
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts


def targets(t):
    return np.eye(4)[t["code"]] * t["mass"][:, :, None]


def benefit(q):
    # Sole survivor from T, sole survivor from CT or no asymmetry.
    a = q[:, :25, 1].sum(1) + q[:, 25:, 2].sum(1)
    b = q[:, :25, 2].sum(1) + q[:, 25:, 1].sum(1)
    return np.c_[a, b, 1 - a - b]


def score(q):
    n = len(q)
    none = 1 - q.sum((1, 2))
    losses = (q[:, :, 1] + q[:, :, 3]) @ np.eye(10)[J] + (q[:, :, 2] + q[:, :, 3]) @ np.eye(10)[I]
    return dict(
        all=np.c_[q.reshape(n, 200), none],
        fate=np.c_[q.sum(1), none],
        swing=benefit(q),
        net_player=losses,
        conversion=q[:, :, 1].sum(1, keepdims=True),
        both=q[:, :, 3].sum(1, keepdims=True),
    )


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    with np.load(OUT / "edgejoint-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        hit = f["full"][:, :50]
        side_free = f["velocity"][:, :50]
    with np.load(OUT / "edgeboard-local.npz") as f:
        hidden = ~f["state"][:, :, 13].any(1)
    truth = score(targets(t))
    loss = {}
    with np.load(OUT / "costfate-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        for name in ("full", "team", "wrong", "state", "pair", "gear", "peer", "velocity"):
            q = f["full" if name == "velocity" else name]
            mass = side_free if name == "velocity" else hit
            out = score(q * mass[:, :, None])
            assert out["all"].min() >= -1e-6
            loss[name] = {k: ((v - truth[k]) ** 2).sum(1) for k, v in out.items()}
    rows = []
    for scope, m in dict(
        all=r >= 0, core=r < n, extra=r >= n, hidden=hidden, unique_or_none=~t["hit"] | t["unique"]
    ).items():
        frame = d.iloc[r[m]]
        w = np.ones(len(frame)) / len(frame)
        for task in truth:
            if scope != "all" and task not in ["all", "swing"]:
                continue
            for ref in ("state", "pair", "gear", "team", "wrong", "velocity"):
                a, b = loss[ref][task][m], loss["full"][task][m]
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        ref=ref,
                        n=len(frame),
                        base=a.mean(),
                        brier=b.mean(),
                        gain=(a - b).mean(),
                        **compare(frame, a - b, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "costjoint.csv", index=False)
    print(df.query("scope=='all' and task in ['all','swing']").iloc[:, :8].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
