"""Enstatite. Is a death without outgoing damage a failure to fire?

Retain Strike firing times and the five outcomes derived from
Augite killer probabilities with Flat's conditional responses.
Transfer Clock and Reverse associations after a 10 percent mixture
with their own independent product to stabilize near-empty bins.
Allow residual probability of gun damage without gun reports.
Fixed development predictions throughout.
"""

import numpy as np
import pandas as pd
from enstatiteclock16 import FILE, truth
from enstatitescore16 import FILE as DUEL
from enstatitescore16 import OUT, assess_one, conditions, development, models, prior, read, scale, terms
from hedenbergitetree16 import FILE as TIME


def outputs(q):
    return dict(
        joint=q.reshape(len(q), 10, -1),
        silent=q[:, :, 5, 0],
        fired=q[:, :, :5, 0].sum(2),
        quick=q[:, :, :2, 0].sum(2),
        early=q[:, :, :2, 1].sum(2),
        no_report_hit=q[:, :, 5, 1:4].sum(2),
    )


def mixed(z, m, s):
    v = models(FILE, z, m, s)
    q = models(DUEL, z, m, s)["flat"].astype(float)
    a = prior(z, m, s)[0]
    p = q * (a / q.sum(3).clip(1e-35))[..., None]
    fate = terms(p)["fate"]
    assert fate.min() > -1e-9
    np.testing.assert_allclose(fate.sum(2), 1, atol=1e-6)
    fate = fate.clip(0, 1)
    fate /= fate.sum(2, keepdims=True)
    clock = models(TIME, z, m, s)["strike"]
    v["product"] = clock[..., None] * fate[:, :, None]
    for k, name in (("clock", "match"), ("reverse", "other")):
        w = v[k].astype(float)
        b = w.sum(2, keepdims=True) * w.sum(3, keepdims=True)
        # Bound the density ratio before matching small cells.
        r = np.minimum(0.9 * w + 0.1 * b, b * 20)
        v[name] = scale(r, clock, fate)
    return v


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    masks = conditions(z, m)
    actual = outputs(truth(z)[m])
    rows = []
    for s in ("strict", "teams", "maps"):
        pred = {k: outputs(v) for k, v in mixed(z, m, s).items()}
        for tag in ("live", "single", "cross", "gap", "miss", "flash"):
            if s != "strict" and tag != "live":
                continue
            i, j = np.where(masks[tag])
            here = dict(r=z["r"][m][i])
            frame = fr.iloc[i].reset_index(drop=True)
            for task, y in actual.items():
                if tag != "live" and task not in ("silent", "fired"):
                    continue
                q = {k: v[task][i, j] for k, v in pred.items()}
                assess_one(rows, here, frame, s, np.ones(len(i), bool), tag, task, y[i, j], q, "match")
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "enstatitelink.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
