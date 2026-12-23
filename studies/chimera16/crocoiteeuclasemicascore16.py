"""Compare roster, trade timing and price changes against a matched refit."""

import crocoiteeuclasemicacue16 as cue
import numpy as np
import pandas as pd
from crocoiteeuclaseindigoscore16 import BOARD, NAMES, common, costs, load, score, targets
from crocoiteeuclaselapisisolate16 import FILE as PRICE
from crocoiteeuclasemicanet16 import FILE as NET
from crocoiteeuclasemicanet16 import OUT, SPLITS


def evaluate(model, refnames, stem):
    b, z, d, plan = load()
    y = targets(b)
    rows = []
    with np.load(PRICE) as f, np.load(BOARD) as c, np.load(model.FILE) as a, np.load(NET) as r:
        for split in SPLITS:
            key = split + "_"
            values = {}
            for mode in [*model.MODES, "one"]:
                p = (r if mode == "one" else a)[key + mode]
                v = costs(b, y, common(p[:, :39]), c[key + "base_table"])
                price = (p[:, 39:] * f[key + "volume_price"]).sum(1)
                values[mode] = np.c_[v, (price - b["win"]) ** 2]
            for ref in refnames:
                score(rows, d, {"all": plan["all"]}, split, stem, values, [*NAMES, "volume"], ref)
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclasemica" + stem + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(cue, ["pad", "shot", "team"], "score")
