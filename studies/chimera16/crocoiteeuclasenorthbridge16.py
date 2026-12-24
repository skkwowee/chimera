"""Round and competing event Brier for the 12-second forecast."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import OUT, losses, score, units
from crocoiteeuclaseknellscore16 import store as knell
from crocoiteeuclasenorthnet16 import SPLITS, panel, store
from crocoiteeuclasenorthreplace16 import merit


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    g = units(dict(r=ids), r, dict(all=keep))
    y = b["win"][q]
    rows = []
    with (
        np.load(store("end")) as net,
        np.load(store("clock")) as old,
        np.load(merit("factor")) as a,
        np.load(knell("price")) as price,
    ):
        target = np.eye(4)[net["outcome"]]
        for split in SPLITS:
            k = split + "_"
            integral = (price[k + "joint"][q] * a[k + "full_law"]).sum(1)
            vals = {"lumen": losses(y, integral)}
            law = {}
            for name in ("clock", "carry", "guard"):
                raw = net[k + name]
                p = raw[:, :4]
                np.testing.assert_allclose(p.sum(1), 1)
                direct = old[k + name][:, 0]
                forecast = p[:, 2] + p[:, 0] * raw[:, 4] + p[:, 3] * raw[:, 5]
                if name == "clock":
                    ref = forecast
                vals[name] = losses(y, forecast)
                vals[name + "Direct"] = losses(y, direct)
                vals[name + "Mix"] = losses(y, (forecast + integral) / 2)
                vals[name + "Move"] = losses(y, (integral + forecast - ref).clip(1e-5, 1 - 1e-5))
                err = (p - target) ** 2
                law[name] = np.c_[err.sum(1), err]
            score(rows, d, g, split, "states", law, ["law", "plant", "ctEnd", "tEnd", "live"], "clock")
            for name in ("lumen", "clock", "carryDirect"):
                score(rows, d, g, split, "value", vals, ["win", "log"], name)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenorthbridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
