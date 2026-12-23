"""Who returns the kill? Separate conditional identity from joint forecasting."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import units
from crocoiteeuclaseindigoscore16 import score
from crocoiteeuclasejasperwatch16 import CUE, NET, OUT, REACT, SPLITS, STAGE, load


def main():
    rows = []
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    i = np.arange(len(r))
    p = b["killer"]
    y = b["y"][i, p]
    alive = b["mask"][i, p]
    many = alive.sum(1) > 1
    clear = b["x"][i, p, :, 10].any(1)
    print("all, multiple, no sight", y.sum(), y[many].sum(), y[many & ~clear].sum())
    plan = units(dict(r=ids), r, dict(all=many, hidden=many & ~clear))
    cond = units(dict(r=ids), r, dict(all=many & y.any(1), hidden=many & ~clear & y.any(1)))
    for split in SPLITS:
        joint = {}
        identity = {}
        for file, modes in [
            (NET, ["zero", "fire"]),
            (CUE, ["shot", "step", "live"]),
            (STAGE, ["staged", "base"]),
            (REACT, ["motion", "audio", "response", "pad", "wrong"]),
        ]:
            with np.load(file) as a:
                for mode in modes:
                    v = a[split + "_" + mode]
                    mass = v[:, 21:26]
                    assert not mass[~alive].any()
                    prob = mass / mass.sum(1, keepdims=True).clip(min=1e-15)
                    np.testing.assert_allclose(prob.sum(1), 1)
                    joint[mode] = np.c_[
                        ((mass - y) ** 2).sum(1) + (mass.sum(1) - y.sum(1)) ** 2,
                        (mass.sum(1) - y.sum(1)) ** 2,
                        (v[:, 35] - (b["lag"][i, p] <= 32)) ** 2,
                    ]
                    identity[mode] = np.c_[
                        ((prob - y) ** 2).sum(1),
                        -np.log((prob * y).sum(1).clip(min=1e-15)),
                        prob.argmax(1) != y.argmax(1),
                    ]
        for ref, models in dict(
            zero=["fire", "shot", "step", "live"], pad=["motion", "audio", "response", "wrong"], base=["staged"]
        ).items():
            for panel, units0, loss, names in [
                ("prospective", plan, joint, ["joint", "reply", "early"]),
                ("conditional", cond, identity, ["actor", "log", "error"]),
            ]:
                score(rows, d, units0, split, panel, {m: loss[m] for m in [ref, *models]}, names, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejasperreply.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
