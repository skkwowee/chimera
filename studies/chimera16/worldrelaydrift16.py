"""Progress toward fixed sites over the half-second before the opening kill."""

import numpy as np
import pandas as pd
from crocoitefeedraw16 import OFF
from worldrelayplant16 import OUT, ROOT, distances, run


def movement(d, x, route, home, c4, base):
    n = len(d)
    t = np.arange(n)
    old = np.empty_like(x)
    offset = np.flatnonzero(OFF == -32).item()
    for (series, demo), g in d.groupby(["series", "demo"]):
        with np.load(ROOT / f"{series}_{demo}.npz") as z:
            rows = g.row.to_numpy()
            np.testing.assert_array_equal(z["t"][rows], g.tick)
            old[g.index] = z["x"][rows, offset]
    prior, old_line = distances(d, old)
    _, line = distances(d, x)
    live = (x[:, :, 5] > 0) & (np.arange(10) < 5)
    valid = live & (old[:, :, 5] > 0)
    change = 900 * (np.log(route.clip(min=1e-9)) - np.log(prior.clip(min=1e-9)))
    print("missing and large changes", sum((live & ~valid).ravel()), (abs(change[valid]) > 180).sum())
    change = np.where(valid[:, :, None], change.clip(-180, 180) / 180, 0)
    progress = np.stack([change[t, :, home], change[t, :, 1 - home]], axis=2)
    has = c4.any(1)
    carrier = c4.argmax(1)
    cost = ((route - route[t, carrier, None, :]) ** 2).sum(2)
    peer = np.where(valid & ~c4, cost, np.inf).argmin(1)
    use = has & valid[t, carrier] & valid[t, peer] & (peer != carrier)
    print("paired", use.sum())
    assert (live[t[use], peer[use]] & ~c4[t[use], peer[use]]).all()
    own = progress[t, carrier] * use[:, None]
    wrong = progress[t, peer] * use[:, None]
    others = valid & ~c4
    group = (progress * others[:, :, None]).sum(1) / others.sum(1).clip(min=1)[:, None]
    group *= use[:, None]

    wrong_group = group + (own - wrong) / others.sum(1).clip(min=1)[:, None]
    step = 900 * (np.log(line.clip(min=1e-9)) - np.log(old_line.clip(min=1e-9)))
    direct = np.stack([step[t, :, home], step[t, :, 1 - home]], axis=2).clip(-180, 180) / 180
    straight = (direct * others[:, :, None]).sum(1) / others.sum(1).clip(min=1)[:, None] * use[:, None]

    def agreement(who, group):
        return np.c_[who * group, (who[:, 0] - who[:, 1]) * (group[:, 0] - group[:, 1])]

    blocks = [base, own, wrong, group, agreement(own, group), np.c_[wrong_group, agreement(wrong, wrong_group)]]
    flags = [
        [1, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 0, 0, 1, 0, 0],
        [1, 1, 0, 1, 0, 0],
        [1, 1, 0, 1, 1, 0],
        [1, 0, 1, 0, 0, 1],
    ]
    names = ["current", "carrier", "peer", "group", "combined", "agreement", "swapped"]
    blocks.append(straight)
    flags = [row + [0] for row in flags] + [[1, 0, 0, 0, 0, 0, 1]]
    names.append("straight_group")
    return np.column_stack(blocks), names, np.repeat(flags, [v.shape[1] for v in blocks], axis=1)


if __name__ == "__main__":
    run(movement)
    ref = pd.read_csv(OUT / "worldrelayplant16_scores.csv")
    score = pd.read_csv(OUT / "worldrelaydrift16_scores.csv")
    np.testing.assert_allclose(ref[ref.model == "both"].brier, score[score.model == "current"].brier, atol=1e-6)
