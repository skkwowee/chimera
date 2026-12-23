"""Raspite. Swap in the prior four-seed weapon-aware survival model.
Hold the clock distributions fixed. Compare with the compact two-seed
survival estimate. Changes combine feature and ensemble effects.
"""

import numpy as np
import pandas as pd
from carminitescore16 import OLD, risk
from raspitescore16 import FILE, LAW, development, g, m, mix, rates, read, scopes, truth


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    a = truth(z)
    y = np.stack([a[:, :, 4], a[:, :, 0] - a[:, :, 4]], 2)
    live = z["live"]
    rows = []
    with np.load(LAW) as f, np.load(OLD) as prior:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
            np.testing.assert_array_equal(z[k], prior[k])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            q = bank[split + "_full"].astype(float)
            pred = dict(
                direct=q[:, :, 0], compact=mix(q, rates(f, split, "stride")), rich=mix(q, risk(prior, split, z))
            )
            err = {}
            for key, p in pred.items():
                v = p - y
                err[key] = (np.concatenate([v**2, v.sum(2, keepdims=True) ** 2], 2) * live[:, :, None]).sum(
                    1
                ) / live.sum(1)[:, None]
            print(split, err["rich"].mean(0))
            for scope, i in scopes(z).items():
                for key in ("direct", "compact"):
                    g.summarize(
                        rows,
                        meta.iloc[i],
                        "brier",
                        split,
                        scope,
                        key + "_vs_rich",
                        ["early", "late", "any"],
                        err[key][i],
                        err["rich"][i],
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "raspitestrong.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
