"""Landmark-only evaluation of deferred first contact and subsequent help."""

import numpy as np
import pandas as pd
from crocoiteeuclaseberylgatejoint16 import FILE, MAP, MODES, OUT, SPLITS
from crocoiteeuclaseopalscore16 import load, score
from crocoiteeuclasequartzlabel16 import FILE as LABEL


def main():
    b, z, d, plan = load()
    s = b["s"]
    n, i, k = np.where(b["mask"])
    j = (1 - i // 5) * 5 + k
    with np.load(MAP) as a:
        reveal = a["side"].any(-1)
    reveal[n, i, k] &= ~z["view"][s[n], 3, i, j] & ~z["veil"][s[n], 3, i, j]
    with np.load(LABEL) as a:
        late = a["late"]
        truth = np.stack([late, late & a["before"], late & a["after"]], -1)
    rows = []
    with np.load(FILE) as f:
        for split in SPLITS:
            bank = {}
            for name in MODES:
                p = f[split + "_" + name + "_aux"].astype(float)
                p[..., 1:] *= p[..., :1]
                loss = (p - truth) ** 2
                bank[name] = np.c_[loss.sum((1, 2)), (loss * reveal[..., None]).sum((1, 2))]
            for ref in ("pad", "both"):
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "forecast",
                    bank,
                    ["contact", "before", "after", "blocked_contact", "blocked_before", "blocked_after"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseberylgatelinks.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
