"""Compare damage race and subsequent outcomes on identical qualifying reads."""

import numpy as np
import pandas as pd
from crocoiteeuclasejoltwin16 import score, units
from crocoiteeuclaseknellanswer16 import OUT, SPLITS, data, designs, store

TARGET = ["victim", "shooter", "chain", "win"]


def main():
    b, d, v = data()
    ids, r = np.unique(v["r"], return_inverse=True)
    groups = units(dict(r=ids), r, dict(all=r >= 0))
    one = units(dict(r=ids), r, dict(later=v["delay"] == 192))
    times = units(dict(r=ids), r, dict(fresh=v["lag"] <= 8, old=v["lag"] > 32))
    rows = []
    y = v["targets"]
    with np.load(store("answer")) as f:
        for split in SPLITS:
            vals = {}
            med = {}
            later = {}
            for name, _ in designs(v):
                k = split + "_" + name + "_round"
                p = f[k]
                q = p[:, :7]
                t = p[:, 7:11]
                diff = (q - v["roles"]) ** 2
                vals[name] = np.c_[diff.sum(1), diff[:, 1:4], ((t - v["tempo"]) ** 2).sum(1), (p[:, 11:] - y) ** 2]
                for key, weights in (("roles", q), ("tempo", t)):
                    price = f[k + "_" + key]
                    pred = (weights[:, :, None] * price).sum(1)
                    med[name + key] = (pred - y) ** 2
                    if name == "act":
                        med["reveal" + key] = ((v[key][:, :, None] * price).sum(1) - y) ** 2
                        for model in ("ordered", "event", "stock"):
                            s = f[split + "_" + model + "_round"]
                            w = s[:, :7] if key == "roles" else s[:, 7:11]
                            med[model + "Fixed" + key] = ((w[:, :, None] * price).sum(1) - y) ** 2
                med[name] = (p[:, 11:] - y) ** 2
                if name in ("act", "ordered", "stock"):
                    for mode in ("round", "away", "read"):
                        a = f[split + "_" + name + "_" + mode]
                        later[name + mode] = np.c_[((a[:, :7] - v["roles"]) ** 2).sum(1), (a[:, 11:] - y) ** 2]
            labels = ["race", "repeat", "self", "ally", "time", *TARGET]
            for ref in ("stock", "act", "ordered", "sight"):
                score(rows, d, groups, split, "race", vals, labels, ref)
            score(rows, d, times, split, "age", {k: vals[k] for k in ("act", "sight", "rotate")}, labels, "act")
            score(rows, d, one, split, "delay", later, ["race", *TARGET], "actround")
            for ref in ("act", "actroles", "ordered"):
                score(rows, d, groups, split, "path", med, TARGET, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseknelltest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
