"""Evaluate burst history on the first event and the entire roster.
Contrast dual identities with the corresponding shared clocks."""

import crocoiteeuclasekyaniteburst16 as burst
import numpy as np
import pandas as pd
from crocoiteeuclasekyaniteeval16 import BOARD, NAMES, OUT, SPLITS, common, costs, dual, load, score, shot, targets
from crocoiteeuclasekyanitefirst16 import decompose, units


def main():
    b, z, d, plan = load()
    truth = targets(b)
    cost, ok, event = decompose(b)
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    groups = units(dict(r=ids), r, dict(clean=ok))
    rows = []
    for model, panel, refs in [(burst, "burst", ["pad", "hist", "burst"]), (dual, "dual", ["base", "clock", "zero"])]:
        with np.load(model.FILE) as a, np.load(shot.FILE) as c, np.load(BOARD) as f:
            for split in SPLITS:
                key = split + "_"
                values = {}
                first = {}
                for mode in list(model.MODES) + ["zero", "shot"]:
                    bank = a if mode in model.MODES else c
                    values[mode] = costs(b, truth, common(bank[key + mode]), f[key + "base_table"])
                    first[mode] = cost(bank[key + mode + "_rate"])
                for ref in refs:
                    score(rows, d, groups, split, panel, first, ["clock", "victim", "identity", "first", "quiet"], ref)
                    if model is burst:
                        score(rows, d, {"all": plan["all"]}, split, panel, values, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekyanitepace.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
