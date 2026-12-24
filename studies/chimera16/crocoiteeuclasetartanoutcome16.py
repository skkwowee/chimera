"""Score expected round values under common and matched reference forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclasesateentime16 import OUT, compare, data, folds, read
from crocoiteeuclasetartanjoint16 import tests as contrasts
from crocoiteeuclasetartanlink16 import store


def main():
    b, d, src, n, *_ = data()
    z = read("value", store)
    o = read("fit", store)
    rows = []
    for k, _, _ in folds(b, src):
        for prefix in ["plain", "trade", "plainmatched", "tradematched"]:
            vals = {
                name[len(k + prefix) :]: ((p - z["y"]) ** 2)[:, None]
                for name, p in z.items()
                if name.startswith(k + prefix)
            }
            vals["warp"] = ((z[k + "warp"] - z["y"]) ** 2)[:, None]
            tests = (
                contrasts()
                + [(tag, "warp") for tag in ["blend", "race", "half", "cover"]]
                + [(tag, "blend") for tag in ["richhit", "strike", "damage", "support", "half"]]
                + [("richhit", "damage")]
            )
            for scope, mask in [("all", n["r"] >= 0), ("open", np.isin(np.arange(len(src)), o["reads"]))]:
                compare(rows, d, n["r"], mask, 0, scope, k[:-1], vals, tests, [prefix])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetartanoutcome.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
