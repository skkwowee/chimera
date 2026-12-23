"""Paired roster and fixed downstream winner scores on common development folds."""

import crocoiteeuclasekyanitedual16 as dual
import crocoiteeuclasekyanitemix16 as mix
import crocoiteeuclasekyaniteshot16 as shot
import crocoiteeuclasekyaniteturn16 as turn
import numpy as np
import pandas as pd
from crocoiteeuclaseindigoscore16 import BOARD, NAMES, OUT, SPLITS, common, costs, load, score, targets


def main():
    b, _, d, plan = load()
    truth = targets(b)
    rows = []
    for model, panel, refs in [
        (turn, "turn", ["pad", "turn", "weight"]),
        (shot, "shot", ["zero", "shot"]),
        (mix, "mix", ["zero", "shot", "clock"]),
        (dual, "dual", ["zero", "base", "clock"]),
    ]:
        with np.load(model.FILE) as a, np.load(shot.FILE) as c, np.load(BOARD) as f:
            for split in SPLITS:
                key = split + "_"
                pp = {k: common(a[key + k]) for k in model.MODES}
                if model in (dual, mix):
                    for k in ["zero", "shot"]:
                        pp[k] = common(c[key + k])
                values = {k: costs(b, truth, v, f[key + "base_table"]) for k, v in pp.items()}
                for ref in refs:
                    score(rows, d, {"all": plan["all"]}, split, panel, values, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekyaniteeval.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
