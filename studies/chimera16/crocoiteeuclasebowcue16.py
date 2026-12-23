"""Separate actor actions and opposing cues while keeping physical geometry fixed."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcdata16 import store as arc
from crocoiteeuclasearcscore16 import END, OUT, SPLITS, load, loss, path, prior, score, unit, units
from crocoiteeuclasebownet16 import store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        y = f["y"].astype(float)
        seen = (f["32_range"][:, :, 2] * f["mask"]).any(1)
        smoke = (f["32_range"][:, :, 4] * f["mask"]).any(1)
        flash = ((f["32_slots"][:, :, 24] < 1) & f["mask"]).any(1)
    keep = a["32_valid"] & a["ok"]
    groups = units(
        dict(r=ids), r, dict(all=keep, clear=keep & seen, hidden=keep & ~seen, utility=keep & (smoke | flash))
    )
    with np.load(arc("gap")) as bank, np.load(store("net")) as net:
        for split in SPLITS:
            base = bank[split + "_context_64"]
            models = {"context": base}
            for key in ("none", "plain", "step", "shot", "damage", "shuffle", "stale", "enemy"):
                p = net[split + "_" + key + "_64"]
                models[key] = p
                if key in ("none", "plain", "enemy"):
                    models[key + "_time"] = unit(base) * p.sum(1, keepdims=True)
                    models[key + "_who"] = unit(p) * base.sum(1, keepdims=True)
            vals = {k: np.c_[loss(a, y, m, 64), (m.sum(1) - (a["lag"] <= 64)) ** 2] for k, m in models.items()}
            score(rows, d, groups, split, "cue", vals, END + ["event"], "context")
            score(rows, d, dict(all=groups["all"]), split, "cue", vals, END + ["event"], "plain")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebowcue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
