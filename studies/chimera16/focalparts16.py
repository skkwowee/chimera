"""Account for the reversal between duel quality and round value.

Swap three components of the first gun kill over all six orders. Later
gun victims, residual roster risk and round payoff are fixed conditional
on the first directed edge. The allocations sum exactly to differences
in held Brier. All clocks preplant, including no first kill. The opening
edge uses equal pauses, round wins use equal series and rounds. Positive
allocations favor the pressure opening over the attack opening.
"""

from itertools import permutations

import numpy as np
import pandas as pd
from commitstrict16 import compare
from edgejoint16 import combine, reduce
from focalprice16 import SPLITS, forecast, parts, readout
from history16 import OUT, development
from order16 import weights
from strandgrid16 import grid
from volleygrid16 import read


def components(split):
    z = readout(split)
    source = parts(z["attack"])
    alt = parts(z["pressure"])
    for key in range(8):
        yield key, combine(*(alt[j] if key & (1 << j) else source[j] for j in range(3)))


def table(split):
    d = development()[0]
    z = readout(split)
    r = z["r"]
    t = read()
    idx = np.searchsorted(t["r"], r)
    np.testing.assert_array_equal(t["r"][idx], r)
    y = np.c_[t["edge"][idx], t["k"][idx] < 0]
    win = d.win.to_numpy()[r]
    values = z["values"]
    score = {}
    for key, p in components(split):
        if key in [0, 7]:
            np.testing.assert_allclose(p, z["pressure" if key else "attack"], atol=1e-8)
        outcome = forecast(p, values)
        score[key] = dict(
            win=(outcome - win) ** 2, edge=((p - y) ** 2).sum(1), side=(reduce(p, "side") - reduce(y, "side")) ** 2
        )
        score[key]["side"] = score[key]["side"].sum(1)
    return score, r


def main():
    d = development()[0]
    g = grid()
    rows = []
    for split in SPLITS:
        loss, r = table(split)
        masks = dict(all=r >= 0, ray=~g["hidden"][r], hidden=g["hidden"][r])
        if split == "strict":
            masks.update(sight=g["aim"][r, :, 1].any(1), cold=g["hidden"][r] & g["quiet"][r])
        for task, original in loss[0].items():
            terms = np.zeros((3, len(r)))
            for order in permutations(range(3)):
                start = 0
                for j in order:
                    end = start + (1 << j)
                    terms[j] += (loss[start][task] - loss[end][task]) / 6
                    start = end
            total = original - loss[7][task]
            np.testing.assert_allclose(total, terms.sum(0), atol=1e-12)
            for scope, m in masks.items():
                frame = d.iloc[r[m]]
                w = weights(frame) if task == "win" else np.ones(len(frame)) / len(frame)
                for key, a in zip(["incidence", "pair", "direction", "total"], [*terms, total], strict=True):
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            part=key,
                            n=len(frame),
                            base=w @ original[m],
                            score=w @ loss[7][task][m],
                            gain=w @ a[m],
                            **compare(frame, a[m], w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "focalparts.csv", index=False)
    print(
        df.query("split=='strict' and scope in ['all','ray'] and task in ['win','edge']")[
            ["scope", "task", "part", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
