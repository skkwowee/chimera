"""Series-paired ablations. One vote per opening after averaging over
eligible player-updates. Never infer audibility from a demo emission."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import NAMES, development, g, m, sample
from crocoiteflashvalue16 import clocks, score, units
from crocoitestridenet16 import FILE


def groups(z, f):
    s, h, q, u = [f[k] for k in ("s", "h", "q", "u")]
    b, r, masks = clocks(z, s, h)
    duel = (u == z["i"][s[q]]) | (u == z["j"][s[q]])
    ok = masks["all"][q]
    quiet = ok & ~duel & f["quiet"]
    unseen = quiet & f["hidden"]
    emitted = f["emission"]
    return (
        b,
        r[q],
        dict(
            all=ok,
            quiet=quiet,
            unseen=unseen,
            step=quiet & emitted,
            unseen_step=unseen & emitted,
            unseen_none=unseen & ~emitted,
        ),
    )


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f:
        b, r, mask = groups(z, f)
        y = f["y"].astype(float)
        plan = units(b, r, mask)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k.removeprefix(split + "_"): f[k].astype(float) for k in f.files if k.startswith(split + "_")}
            loss = {k: (v - y) ** 2 for k, v in bank.items()}
            score(rows, d, plan, split, "motion", loss, NAMES, "full")
            if split == "strict":
                score(rows, d, plan, split, "raw", dict(step=loss["step"], bare=loss["bare"]), NAMES, "step")
            for name, a in mask.items():
                rows.append(
                    dict(
                        panel="rate",
                        split=split,
                        scope=name,
                        design="full",
                        endpoint="give",
                        n=a.sum(),
                        observed=y[a, 3].mean(),
                        forecast=bank["full"][a, 3].mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitestridescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
