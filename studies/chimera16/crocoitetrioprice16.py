"""Factorial first-pair and response geometry across fixed clocks.
Integrate predicted sequence probabilities with training-fold round odds."""

import numpy as np
import pandas as pd
from crocoitecontestscore16 import first
from crocoitecontestvalue16 import OUT, context, integrate, score
from crocoitetriofirst16 import EDGE, development, g, read, sample
from crocoitetriofirst16 import FILE as START
from crocoitetriopeek16 import FILE
from crocoitetrioscore16 import lift, metrics


def main():
    z = sample()
    d = development()[0]
    a = read()
    s, h, u = [a[k] for k in ("s", "h", "u")]
    _, x, y, plan = context(z, d, s, h, u)
    rows = []
    with np.load(EDGE) as e, np.load(START) as f, np.load(FILE) as b:
        pair, slot, trade = [e[k] for k in ("pair", "slot", "trade")]
        path = np.where(pair == 50, 0, 1 + (pair >= 25).astype(int)) + trade * 2
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            direct, board = integrate(x, y, (tr[:, s], te[:, s]), path, 5)
            loss = {}
            pred = dict(direct=direct)
            for name, left, right in (
                ("full", "peek", "peek"),
                ("none", "zero", "zero"),
                ("edge", "peek", "zero"),
                ("reply", "zero", "peek"),
                ("side", "side", "side"),
                ("reverse", "reverse", "reverse"),
            ):
                if split != "strict" and name in ("side", "reverse"):
                    continue
                start = f[split + "_" + left]
                p = lift(f, b, split, right, left)
                mass = p.sum(2)
                diff = start[:, :50] - mass
                cells = np.c_[
                    start[:, 50], diff[:, :25].sum(1), diff[:, 25:].sum(1), mass[:, :25].sum(1), mass[:, 25:].sum(1)
                ]
                np.testing.assert_allclose(cells.sum(1), 1.0, atol=1e-5)
                pred[name] = (cells * board).sum(1)
                m = metrics(p, pair, slot, trade)[0]
                loss[name] = np.c_[m, start.argmax(1) != pair, -np.log(start[np.arange(len(s)), pair].clip(1e-12))]
                top = p.reshape(len(s), -1).argmax(1)
                prob = p.reshape(len(s), -1).max(1)
                for cut in (0.1, 0.15, 0.2):
                    pick = first(a, z, prob, cut, s >= 0)
                    good = pick[trade[pick] & (top[pick] == 4 * pair[pick] + slot[pick])]
                    rows.append(
                        dict(
                            panel="call",
                            scope="all",
                            design=name,
                            split=split,
                            n=len(pick),
                            cut=cut,
                            expected=prob[pick].mean(),
                            hits=len(good),
                            lead=np.median(a["first"][good]) if len(good) else np.nan,
                            reply=np.median(a["reply"][good]) if len(good) else np.nan,
                        )
                    )
            score(
                rows, d, plan, split, "accuracy", loss, ["log", "binary", "brier", "trade", "error", "pairlog"], "full"
            )
            score(rows, d, plan, split, "win", {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}, ["win"], "full")
            print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitetrioprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
