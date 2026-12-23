"""Raspite. Is warning underconfidence a calibration slope problem?
Keep the raw-model gate and chosen slot fixed. Sweep fixed changes
in odds of any injury versus no injury. The early/late mixture
is untouched. No temperature is fitted using held observations.
"""

import numpy as np
import pandas as pd
from raspitescore16 import FILE, LAW, arms, development, g, m, read, truth
from seranditescore16 import e


def change(p, scale):
    total = p.sum(1)
    return p * scale / (1 + (scale - 1) * total[:, None])


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    a = truth(z)
    y = np.stack([a[:, :, 4], a[:, :, 0] - a[:, :, 4]], 2)
    rows = []
    with np.load(LAW) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = arms(z, split, f, bank)["full"]
            for gate in (1.0, 0.15):
                top = np.where(z["live"] & (p[:, :, 0] <= gate), p[:, :, 1], -1)
                slot = top.argmax(1)
                for cut in (0.2, 0.25, 0.3):
                    i = e.first_crossing(z, top.max(1), cut)
                    u = slot[i]
                    target = y[i, u]
                    raw = p[i, u]
                    base = (raw - target) ** 2
                    for scale in (1.0, 1.25, 1.5, 2.0):
                        q = change(raw, scale)
                        err = (q - target) ** 2
                        tmp = []
                        g.summarize(tmp, meta.iloc[i], "brier", split, "first", "odds", ["early", "late"], base, err)
                        for j, r in enumerate(tmp):
                            r.update(
                                gate=gate, cut=cut, scale=scale, forecast=q[:, j].mean(), observed=target[:, j].mean()
                            )
                            rows.append(r)
                    if gate == 0.15 and cut == 0.25:
                        print(split, len(i), raw.mean(0), target.mean(0))
    pd.DataFrame(rows).to_csv(m.OUT / "raspitecal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
