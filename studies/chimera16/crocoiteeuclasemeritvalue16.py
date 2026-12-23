"""Separate better names, updated value weights, and revealing outcomes in hindsight."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import load, load_data, losses, score, units
from crocoiteeuclaseknellscore16 import store as knell
from crocoiteeuclasemeritfactor16 import OUT, SPLITS, store


def main():
    b, z, d, _ = load()
    f, _ = load_data()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(store("factor")) as a, np.load(store("price")) as price, np.load(knell("price")) as prior:
        q = a["q"]
        keep = f["keep"][q]
        g = units(dict(r=ids), r[q], dict(all=keep))
        target = b["win"][q]
        for split in SPLITS:
            k = split + "_"
            vals = {}
            delta = {}
            for name in ("flat", "stock", "wrong", "pressure", "all", "fake"):
                p = price[k + name]
                vals[name + "Reveal"] = losses(target, p[np.arange(len(q)), price["actual"]])
                for tag in ("base", "teams", "full", "identity"):
                    pred = (a[k + tag + "_mass"] * p).sum(1)
                    vals[name + tag] = losses(target, pred)
                delta[name] = np.c_[
                    vals[name + "full"] - vals[name + "teams"], vals[name + "identity"] - vals[name + "base"]
                ]
            delta["zero"] = np.zeros_like(delta["all"])
            vals["direct"] = losses(target, prior[k + "direct"][q])
            vals["knell"] = losses(target, (prior[k + "joint"][q] * a[k + "full_law"]).sum(1))
            for ref in ("flatfull", "allfull", "flatReveal"):
                score(rows, d, g, split, "price", vals, ["win", "log"], ref)
            score(rows, d, g, split, "identity", delta, ["newWin", "newLog", "oldWin", "oldLog"], "zero")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemeritvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
