"""Who returns the kill? Separate conditional identity from joint forecasting."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import units
from crocoiteeuclaseindigoscore16 import OUT, SPLITS, load, score
from crocoiteeuclasekyaniteeval16 import dual, mix, shot, turn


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
        for bank, prefix in [(turn, "t"), (shot, "s"), (mix, "m"), (dual, "d")]:
            with np.load(bank.FILE) as a:
                for mode in bank.MODES:
                    v = a[split + "_" + mode]
                    mode = prefix + mode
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
            szero=["sshot", "starget", "sgun", "swrong", "sstep", "mclock", "mselector", "dbase", "dclock"],
            tpad=["tturn", "tmove", "ttotal", "tweight", "twrong"],
            dbase=["dfull", "dclock", "dselector", "dwrong", "dtarget", "dstep"],
            mclock=["mturnid", "mmoveid", "mcueid", "dclock", "sshot", "mwrongclock", "mtargetclock"],
        ).items():
            for panel, units0, loss, names in [
                ("prospective", plan, joint, ["joint", "reply", "early"]),
                ("conditional", cond, identity, ["actor", "log", "error"]),
            ]:
                score(rows, d, units0, split, panel, {m: loss[m] for m in [ref, *models]}, names, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekyanitereply.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
