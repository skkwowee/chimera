"""Does identifying a trade help value an otherwise balanced two-death
sequence? Price equal losses with and without a direct trade."""

import numpy as np
import pandas as pd
from crocoiteeuclasenacrereact16 import FILE as REACT
from crocoiteeuclasenacrewin16 import FILE, GRID, OUT, SPLITS, graph, labels, load, losses, m, score


def main():
    rows = []
    b, z, d, plan = load()
    trade, _, _, _, tie = labels(b, z)
    first, second = graph(b)[:2]
    count = (first.astype(int) + second).reshape(-1, 2, 25).sum(-1)
    actual = (count[:, None] == GRID).all(2).astype(float)
    assert np.all(actual[trade, 5])
    design = 4 * np.stack([GRID[:, 1] - GRID[:, 0], GRID.sum(1)], 1)
    with np.load(FILE) as a, np.load(REACT) as f:
        for split in SPLITS:
            key = split + "_"
            for group in ("tie", "trade", "both"):
                extras = ["tie", "trade"] if group == "both" else [group]
                label = np.column_stack(
                    [actual @ design, *[4 * (actual[:, 5] if k == "tie" else trade.astype(float)) for k in extras]]
                )
                base = np.zeros((len(tie), 6))
                table = np.zeros((len(tie), 7))
                for tr, te in zip(b[key + "tr"], b[key + "te"], strict=True):
                    tr = tr & ~tie
                    xx, st = m.transform(b["state"], tr)
                    u = st(b["state"][te])
                    ref = m.logistic(np.c_[xx, actual[tr] @ design], b["win"][tr], penalty=120)
                    base[te] = m.expit((u @ ref[:-2])[:, None] + design @ ref[-2:])
                    coef = m.logistic(np.c_[xx, label[tr]], b["win"][tr], penalty=120)
                    query = np.column_stack(
                        [
                            design[[0, 1, 2, 3, 4, 5, 5]],
                            *[4 * ((np.arange(7) >= 5) if k == "tie" else (np.arange(7) == 6)) for k in extras],
                        ]
                    )
                    table[te] = m.expit((u @ coef[: xx.shape[1]])[:, None] + query @ coef[xx.shape[1] :])
                for mode in ("shared", "unit", "full"):
                    v = a[key + mode + "_law"].astype(float)
                    p = v[:, 1:]
                    values = {"base": losses(b["win"], (base * p).sum(1))}
                    for name in ("own", "constant", "cue"):
                        if name == "own":
                            q = v[:, 0]
                        else:
                            law = f[key + name + "_law"]
                            q = np.minimum(p[:, 5], law[:, 0])
                        mass = np.c_[p[:, :5], (p[:, 5] - q).clip(min=0), q]
                        np.testing.assert_allclose(mass.sum(1), 1, atol=1e-6)
                        values[name] = losses(b["win"], (table * mass).sum(1))
                    score(rows, d, {"all": plan["all"]}, split, mode + "_" + group, values, ["win", "nll"], "base")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenacreconvert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
