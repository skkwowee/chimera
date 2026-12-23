"""Winner proper scores at fixed prior risk and for all retained development landmarks."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import losses, score, units
from crocoiteeuclaseumberprice16 import add
from crocoiteeuclasevergenet16 import OUT, SPLITS, load, path, store


def masks(a, gate, k, h):
    keep = gate[k + "keep"]
    risk = gate[k + "mass"]
    clean = ~a[str(h) + "_damage"].any(1)
    return dict(all=keep, quiet=keep & (risk < 0.25), active=keep & (risk >= 0.25), clean=keep & clean)


def read(g, k):
    return {
        name[len(k) :]: g[name] for name in g.files if name.startswith(k) and name[len(k) :] not in ("mass", "keep")
    }


def learned(f, g, k):
    p = read(g, k)
    for name in f.files:
        if not name.startswith(k):
            continue
        tag = name[len(k) :]
        if tag.startswith("response") and tag.split("_")[1] in ("health10", "direct2", "direct20"):
            continue
        p[tag] = add(p["base"], f[name], 1)
        if tag.endswith(("side20", "combined20", "nonlinear20", "direct20")):
            p["mix_" + tag] = (p["full"] + p[tag]) / 2
    return p


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("gate")) as g:
        for split in SPLITS:
            for h in (16, 32):
                k = f"{split}_{h}_"
                groups = units(dict(r=ids), r, masks(a, g, k, h))
                values = {j: losses(b["win"], v) for j, v in read(g, k).items()}
                score(rows, d, groups, split, str(h), values, ["win", "log"], "full")
                print(k)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevergescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
