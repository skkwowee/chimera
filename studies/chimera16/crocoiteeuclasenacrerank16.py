"""Transductive rank diagnostics only. Keep each fold's exact unordered
forecast values and sort them on another predictor. No outcomes used."""

import numpy as np
import pandas as pd
from crocoiteeuclasenacrebend16 import FILE as BEND
from crocoiteeuclasenacrecal16 import FILE as CAL
from crocoiteeuclasenacrechain16 import FILE as CHAIN
from crocoiteeuclasenacrereact16 import FILE as REACT
from crocoiteeuclasenacrescore16 import OUT, SPLITS, labels, load, losses, score


def assign(p, rank, te):
    out = np.zeros_like(p)
    for mask in te:
        ix = np.flatnonzero(mask)
        out[ix[np.argsort(rank[ix], kind="stable")]] = np.sort(p[ix])
    np.testing.assert_array_equal(np.sort(out), np.sort(p))
    return out


def main():
    b, z, d, _ = load()
    trade, _, times, plan, tie = labels(b, z)
    rows = []
    with np.load(CAL) as c, np.load(CHAIN) as a, np.load(BEND) as f, np.load(REACT) as e:
        for split in SPLITS:
            k = split + "_"
            prob = dict(
                raw=c[k + "raw"],
                gate=c[k + "gate"],
                shared=a[k + "shared"],
                direct=a[k + "direct"],
                round=f[k + "round"],
                near=e[k + "near"],
                cue=e[k + "cue"],
                constant=e[k + "constant"],
                wrong=e[k + "wrong"],
            )
            for ref in ("gate", "shared", "cue"):
                values = {
                    name: losses(trade.astype(float), assign(prob[ref], v, b[k + "te"])) for name, v in prob.items()
                }
                score(rows, d, {"all": plan["all"]}, split, ref, values, ["trade", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenacrerank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
