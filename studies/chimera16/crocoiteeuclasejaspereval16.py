"""Hold the landmarks, team prices and geometry fixed across experiments."""

import crocoiteeuclasejasperaux16 as aux
import crocoiteeuclasejaspercue16 as cue
import crocoiteeuclasejaspernet16 as net
import crocoiteeuclasejasperreact16 as react
import crocoiteeuclasejasperstage16 as stage
import numpy as np
import pandas as pd
from crocoiteeuclaseindigoscore16 import BOARD, NAMES, common, costs, load, score, targets
from crocoiteeuclaseindigoshrink16 import FILE as REF


def main():
    b, _, d, plan = load()
    truth = targets(b)
    for model, name, panel, refs in [
        (net, "score", "cues", ["zero", "none"]),
        (aux, "contact", "contact", ["direct", "none"]),
        (stage, "process", "process", ["base", "none"]),
        (cue, "timing", "cues", ["zero", "fire", "shot"]),
        (react, "orient", "orient", ["pad", "motion", "response", "audio"]),
    ]:
        rows = []
        with np.load(model.FILE) as a, np.load(net.FILE if model is cue else REF) as c, np.load(BOARD) as f:
            for split in net.SPLITS:
                key = split + "_"
                pp = {k: common(a[key + k]) for k in model.MODES}
                for k in ["zero", "fire", "both"] if model is cue else ["none"]:
                    pp[k] = common(c[key + k])
                values = {k: costs(b, truth, v, f[key + "base_table"]) for k, v in pp.items()}
                for k, v in pp.items():
                    print(split, k, *v[:, 21:25].mean(0).round(5))
                for ref in refs:
                    score(rows, d, {"all": plan["all"]}, split, panel, values, NAMES, ref)
        pd.DataFrame(rows).to_csv(
            net.OUT / ("crocoiteeuclasejasper" + name + ".csv"), index=False, float_format="%.10f"
        )


if __name__ == "__main__":
    main()
