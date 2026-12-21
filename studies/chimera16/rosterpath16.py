"""Which gun victims must the final casualty set contain?

Refit tandempace without changing a coefficient. Recover the joint
probability of a team's total losses and which of its five players
have to be included, retaining the C4 state until the final sum.
For a plant within five seconds no gun death is compulsory. Otherwise
both known gun losses precede the checkpoint. Check every marginal
against the existing held numbers model. No held onset, gun victim
or endpoint is used to choose a path.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from breachgrid16 import MASK, grid
from commitjoint16 import data
from history16 import OUT, development, load_forecasts
from replymix16 import load
from rostergrid16 import BITS, CHOICE, K
from tandemflow16 import decode, fit, linear, risk
from tandemgrid16 import EX, INDEX, MIN, MODE, ST, actual
from tandempace16 import pace
from volleyfirst16 import folds

SETS = np.flatnonzero(K <= 2)
CODE = MASK.reshape(56, 2, 5).astype(int) @ BITS
ASSIGN = CODE[:, :, None] == SETS
assert ASSIGN.sum(2).min() == 1
INCLUDE = CHOICE[SETS] @ CHOICE.T == K[SETS, None]


def marginals(bank):
    w = bank.reshape(-1, 2, 6, 6)
    return np.stack([w.sum(3)[:, :, :5], w.sum(2)[:, :, :5]], axis=2)


def detail(num, path, early, mid, late, a, b):
    rows, col = np.where(path > 0)
    room = num[rows] - MIN[col]
    first = decode(a, rows, col, room, False)
    other = decode(b, rows, col, room, True)
    one = first[:, 0, :, None] * other[:, 1]
    two = first[:, 1, None, :] * other[:, 0].transpose(0, 2, 1)
    avg = (one + two) / 2
    p = np.stack([avg.sum(2), avg.sum(1)], axis=1)
    out = np.zeros((len(num), 2, 2, 5, len(SETS)))
    for j in np.unique(col):
        mask = col == j
        i = rows[mask]
        end = MODE[j]
        stage = ST[j]
        sel = np.flatnonzero(EX[j] == INDEX)
        joint = early[i[:, None], sel] * mid[i[:, None], sel, stage] * late[i[:, None], sel, stage, end]
        for team in (0, 1):
            if stage == 3:
                named = np.zeros((len(i), len(SETS)))
                named[:, 0] = joint.sum(1)
            else:
                named = joint @ ASSIGN[sel, team]
            offset = MIN[j, team]
            out[i, end, team, offset:] += p[mask, team, : 5 - offset, None] * named[:, None, :]
    return out


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    z = labels()
    r = z["r"]
    b = grid()
    g, _ = data()
    with np.load(OUT / "tandemgrid-local.npz") as f:
        for y in [f, g, b]:
            np.testing.assert_array_equal(r, y["r"])
        x = np.concatenate([f["base"], f["view"], f["cues"], pace(g, h, "pace")], axis=2)
    num = group(z["before"])
    m = actual(b, z)
    part = risk(num, num - group(z["alive"]), z["valid"], m)
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, folds_ = folds(d, r, len(dev), split)
        ix = r[use]
        path = load("tandemgrid", split, ix)["full"]
        start = load("breachgrid", split, ix)["pressure"]
        access = load("breachflow", split, ix)["table"]
        end = load("passageflow", split, ix)["table"]
        hold = load("tandempace", split, ix)["full"]
        joint = np.zeros((len(ix), 2, 2, 5, len(SETS)))
        for it, (a, v) in enumerate(folds_):
            loc = v[use]
            p, q = [linear(fit(x, m, part, a, c), x[v]) for c in [False, True]]
            joint[loc] = detail(num[v], path[loc], start[loc], access[loc], end[loc], p, q)
            if it % 20 == 0:
                print(split, it, flush=True)
        expected = marginals(hold)
        err = abs(joint.sum(4) - expected)
        assert err.max() < 1e-7
        assert not joint[:, :, :, np.arange(5)[:, None] < K[SETS]].any()
        assert not ((joint.sum((1, 3)) @ CHOICE[SETS])[~z["before"][use].reshape(-1, 2, 5)] > 0).any()
        np.savez(OUT / f"rosterpath-{split}-local.npz", r=ix, joint=joint)
        for j in range(2):
            for s in range(2):
                v = joint[:, j, s].sum(0)
                i = np.arange(5)
                rows.append(
                    dict(
                        split=split,
                        mode=j,
                        side=s,
                        n=len(ix),
                        error=err[:, j, s].max(),
                        mass=v.sum(),
                        avg=((v.sum(1) @ i) / v.sum()),
                        known=(v.sum(0) @ K[SETS]) / v.sum(),
                        share=(v.sum(0) @ K[SETS]) / (v.sum(1) @ i),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rosterpath.csv", index=False)
    print(df.query("split=='strict'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
