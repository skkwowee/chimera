"""Compare stronger direct classifiers and remove response-specific updates."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaserelayweight16 import OUT, SPLITS, panel, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    with np.load(store("grid")) as n, np.load(store("control")) as ctrl, np.load(store("exchange")) as net:
        r = n["r"]
        y = net["y"]
        for split in SPLITS:
            k = split + "_"
            vals = {key[len(k) :]: ctrl[key] for key in ctrl if key.startswith(k) and not key.endswith("price")}
            for tag in ("access", "vision", "cue", "wrong", "range", "static"):
                p = net[k + tag][:, 1:]
                vals[tag + "Tree"] = (p * net[k + "accessPrice"]).sum(1)
                vals[tag + "Rich"] = (p * ctrl[k + "price"]).sum(1)
            vals["direct"] = net[k + "cue"][:, 0]
            vals["mix"] = (vals["cueRich"] + vals["cuePlus"]) / 2
            loss = {key: ((v - y) ** 2)[:, None] for key, v in vals.items()}
            tests = [(key, "cueTree") for key in vals if key != "cueTree"] + [
                (key, "cueRich")
                for key in ("mix", "cuePlus", "staticPlus", "wrongRich", "rangeRich", "accessRich", "visionRich")
            ]
            for scope, mask in dict(all=r >= 0, opening=n["age"] == 32, late=n["age"] >= 1280).items():
                compare(rows, d, r, mask, 0, scope, split, loss, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaserelayaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
