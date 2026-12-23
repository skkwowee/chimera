"""Prospective scoring on untied reads, with round weights and series intervals."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigolinks16 import labels
from crocoiteeuclaseindigoscore16 import load, losses, score
from crocoiteeuclasenacrecal16 import FILE, MODES, OUT, SPLITS


def evaluate(file, modes, refs, name):
    rows = []
    b, z, d, _ = load()
    trade, _, times, plan, tie = labels(b, z)
    with np.load(file) as f, np.load(FILE) as c:
        for split in SPLITS:
            key = split + "_"
            values = {}
            for k in dict.fromkeys([*modes, *refs]):
                p = (f if key + k in f else c)[key + k]
                values[k] = losses(trade.astype(float), p)
                print(split, k, p[~tie].sum().round(2), flush=True)
            for ref in refs:
                score(rows, d, {"all": plan["all"]}, split, name, values, ["trade", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclasenacre" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(FILE, MODES, ["raw", "platt", "gate"], "score")
