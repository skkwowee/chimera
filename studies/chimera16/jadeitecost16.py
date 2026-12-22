"""Jadeite. Can learning sight paths help the existing round model?

Use each directed pair's predicted gun kill with and without
reply. For each victim cap total killer probability at one by
proportional scaling. Allocate the remaining mass to Augite's
nonlethal branches in their predicted proportions. Hold the
opponent dependence parameters and team prices fixed. Test on
scheduled readings only. Development spectator forecasts.
"""

import numpy as np
import pandas as pd
from jadeitepath16 import FILE, OUT, assess_one, development, models, read, sample
from jadeitescore16 import OLD, SAVE, collect, context, forecasts, injury, label, selected, truth


def replacement(base, p):
    # Preserve the mix of nonlethal injury and no injury.
    k = p.reshape(len(p), 10, 5, 8, 4).sum(3)[..., 2:].reshape(-1, 10, 10).astype(float)
    total = k.sum(2, keepdims=True)
    k /= total.clip(1)
    q = base[:, :, :21].copy()
    q[:, :, 10:20] = 0
    q *= (1 - k.sum(2, keepdims=True)).clip(0, 1) / q.sum(2, keepdims=True).clip(1e-14)
    q[:, :, 10:20] = k
    np.testing.assert_allclose(q.sum(2), 1, atol=2e-6)
    return q


def main():
    z = read()
    m, y, masks, _, _, _ = sample(z)
    keep = z["dt"] == 16
    h = m[keep]
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    a = collect(truth(z))[m, :, :21]
    actual = y.reshape(-1, 10, 5, 8, 4).sum(3)[..., 2:].reshape(-1, 10, 10)
    np.testing.assert_allclose(actual, a[:, :, 10:20], atol=1e-6)
    win = z["win"][m].astype(float)
    team = np.eye(36)[label(z, *injury(z)[:2])[0][m]]
    rows = []
    for s in ("strict", "teams", "maps"):
        raw = models(FILE, z, keep, s)
        cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
        with np.load(SAVE) as f:
            rates = f[s + "_base_rates"][h]
        q = {k: v[h, :, :21].astype(float) for k, v in forecasts(z, keep, s).items() if k in ("angle", "augite")}
        for key in ("direct", "chain", "reverse", "flat"):
            q[key] = replacement(q["augite"], raw[key])
        q["half"] = (q["chain"] + q["augite"]) / 2
        joint = {k: context(v, cross)[2] for k, v in q.items()}
        odds = {k: (rates * p).sum(1) for k, p in joint.items()}
        for tag in ("live", "emerge", "multiple"):
            select = masks[tag].any((1, 2))
            for key, b, p in (("win", win, odds), ("team", team, joint), ("injury", a, q)):
                assess_one(rows, here, fr, s, select, tag, key, b, p, "chain")
        print(s, {k: round(float(((v - win) ** 2).mean()), 8) for k, v in odds.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "jadeitecost.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
