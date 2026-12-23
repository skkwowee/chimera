"""Before injury vs during the exchange. Same cohort and clock as
crocoiteechocross. All positions retain the +32 survivors, so earlier
features use current roster information. Pre means 32 ticks before
injury and can already include contact. Role features attach support
to the eventual shooter and victim, known at prediction time. Wrong
rotates these roles among living teammates. Distances are Euclidean.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m, plans, price, truth
from crocoitebuynet16 import FILE, rotate
from crocoitec4focus16 import models
from crocoiteechocross16 import angles
from crocoiteechorays16 import poses


def formation(z, state, h):
    live = z["live"] & (state[:, :, 5] > 0)
    side = np.arange(10) // 5
    teammates = (side[:, None] == side) & ~np.eye(10, dtype=bool)
    opponents = side[:, None] != side
    valid = live[:, :, None] & live[:, None, :]
    delta = state[:, :, None, :3] - state[:, None, :, :3]
    prox = np.exp(-np.linalg.norm(delta, axis=3) / 650) * valid
    friend = (prox * teammates).max(2)
    rival = (prox * opponents).max(2)
    vis = valid & opponents & z["clear"][:, h]
    aim = vis * np.exp(-z["angle"][:, h] / 17.19)
    # A nearby ally who is looking at a threat to this player.
    cover = (aim.transpose(0, 2, 1) @ aim.transpose(0, 2, 1)) * teammates
    response = (cover * prox).max(2)
    close = friend * rival
    pool = [friend, rival, close, response]
    total = np.column_stack([v[:, :5].sum(1) - v[:, 5:].sum(1) for v in pool])
    row = np.arange(len(live))
    peer = rotate(live)

    def roles(wrong):
        out = []
        for role in ("i", "j"):
            a = z[role]
            b = peer[row, a] if wrong else a
            sign = live[row, a] * (1 - 2 * (a // 5))
            out.extend([v[row, b] * sign for v in pool])
        return np.column_stack(out)

    return total, roles(False), roles(True)


def main():
    d, z, bank = data(FILE)
    x = models(d, z)
    base = np.c_[x["clock"], x["both"][:, -8:]]
    off, grid = poses(z)
    ix = np.searchsorted(off, [-32, 0, 32])
    np.testing.assert_array_equal(off[ix], [-32, 0, 32])
    pre, impact, now = grid[:, ix].transpose(1, 0, 2, 3)
    np.testing.assert_array_equal(now, z["x"][:, 2])
    pre = pre.copy()
    missing = (pre[:, :, 5] <= 0) & (impact[:, :, 5] > 0)
    pre[missing] = impact[missing]
    print("missing", missing.sum())
    v = angles(z)
    # angles uses the first 'prior' position and middle ray slice.
    earlier = angles(dict(z, x=pre[:, None], clear=z["clear"][:, [0, 0]], angle=z["angle"][:, [0, 0]]), True)
    a, b, c = formation(z, pre, 0)
    e, f, _ = formation(z, impact, 1)
    i, j, _ = formation(z, now, 2)
    designs = dict(
        base=base,
        pre=np.c_[base, a, b],
        impact=np.c_[base, e, f],
        now=np.c_[base, i, j],
        pooled=np.c_[base, a],
        wrong=np.c_[base, a, c],
        both=np.c_[base, a, b, i, j],
        preangle=np.c_[base, earlier[:, 4:6].reshape(len(a), -1)],
        nowangle=np.c_[base, v[:, 4:6].reshape(len(a), -1)],
    )
    win = d.win.to_numpy()[z["r"]].astype(float)
    delta = truth(z)[1]
    units = groups(z)
    units["potential"] = plans(z, v[:, 0].sum(1) > 0)["round"]
    units["setup"] = plans(z, earlier[:, 0].sum(1) > 0)["round"]
    units["noearly"] = plans(z, ~z["clear"][:, 0].any((1, 2)))["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = bank[split + "_combined"][:, 10:21]
        losses = {}
        for key, design in designs.items():
            cost, direct = price(design, win, delta, cv)
            losses[key] = np.c_[((cost * p).sum(1) - win) ** 2, (direct - win) ** 2]
        for scope, (r, reduce) in units.items():
            meta = d.iloc[r].reset_index(drop=True)
            err = {k: reduce(vv) for k, vv in losses.items()}
            if scope in ("round", "potential", "setup", "noearly"):
                print(split, scope, len(r), {k: round(float(vv[:, 0].mean()), 6) for k, vv in err.items()}, flush=True)
            for lhs, rhs in [(k, "pre") for k in designs if k != "pre"] + [
                ("base", "preangle"),
                ("nowangle", "preangle"),
                ("base", "now"),
                ("now", "both"),
            ]:
                g.summarize(
                    rows, meta, "formation", split, scope, lhs + "_vs_" + rhs, ["win", "direct"], err[lhs], err[rhs]
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteonsetform.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
