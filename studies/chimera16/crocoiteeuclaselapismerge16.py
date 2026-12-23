"""Combine forecasts by preserving the reference distribution of counts
conditional on the signed margin and whether any gun death occurs."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigoscore16 import losses, score
from crocoiteeuclaselapisisolate16 import BITS, FILE, MASK, OUT, SPLITS, load
from crocoiteeuclaselapislaw16 import FILE as LAW
from crocoiteeuclaselapisscale16 import FILE as SCALE


def main():
    rows = []
    b, _, d, plan = load()
    grid = np.indices((6, 6)).reshape(2, -1).T
    groups = 5 + grid[:, 1] - grid[:, 0]
    groups[0] = 11
    state = BITS.reshape(-1, 2, 5).sum(-1).astype(int) @ np.array([6, 1])
    with np.load(FILE) as f, np.load(MASK) as r, np.load(SCALE) as a, np.load(LAW) as c:
        for split in SPLITS:
            key = split + "_"
            ref = r[key + "zero"] @ np.eye(36)[state]
            denom = ref @ np.eye(12)[groups]
            for name in ("base", "volume", "count"):
                table = f[key + name + "_price"]
                num = (ref * table) @ np.eye(12)[groups]
                board = np.divide(num, denom, out=np.zeros_like(num), where=denom > 0)
                np.testing.assert_allclose((board * denom).sum(1), f[key + name + "_zero"], atol=1e-9)
                values = {}
                for model in ("actor", "small", "mid", "one", "two", "four", "individual", "total"):
                    v = (c if model == "actor" else a)[key + model]
                    mass = np.c_[v[:, 10:21], v[:, 31]]
                    mass[:, 5] -= v[:, 31]
                    assert mass.min() > -1e-10 and mass[denom == 0].max(initial=0) < 1e-10
                    values[model] = losses(b["win"], (mass * board).sum(1))
                for mode in ("base", "volume", "count"):
                    values[mode + "_zero"] = losses(b["win"], f[key + mode + "_zero"])
                for refname in ("actor", "base_zero", "volume_zero"):
                    score(rows, d, {"all": plan["all"]}, split, name, values, ["win", "nll"], refname)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselapismerge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
