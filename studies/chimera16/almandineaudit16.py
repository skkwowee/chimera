"""Almandine. Fixed-time updates on every active development gun kill.

Take the most recent qualifying kill forecast within one second.
When enough time has elapsed allow its +32 Zeolite revision, then
+64 Almandine. Carry forward the last available estimate where the
round ended or no update is possible. Never substitute terminal truth.
Score every clock and compare equal weighting by round.
"""

import numpy as np
import pandas as pd
from almandinenet16 import OUT, SPLITS
from orchidvalue16 import observed, panel, predictors
from orchidvalue16 import read as dataset
from rubyscore16 import bootstrap, development, first


def main():
    z = dataset()
    d = development()[0]
    raw, ctrl = predictors(z)
    obs = observed(z)
    rows = []
    for s in SPLITS:
        i, bank, _ = panel(z, *obs, raw, ctrl, s)
        base = bank["chain"]
        r = z["r"][i]
        t = z["tick"][i]
        y = z["frame"].win.to_numpy(float)[i]
        with np.load(OUT / f"zeolitevalue-{s}-local.npz") as f:
            k = np.searchsorted(i, f["idx"])
            np.testing.assert_array_equal(i[k], f["idx"])
            np.testing.assert_array_equal(z["kills"][i[k]], f["kills"])
            np.testing.assert_allclose(base[k], f["base"], atol=2.0e-8)
            early = base.copy()
            early[k] = f["moderate"]
            h = k
        b = np.arange(len(i))
        alt = b.copy()
        for j in b:
            same = b[(r == r[j]) & (t > t[j]) & (t <= t[j] + 64)]
            if len(same):
                alt[j] = same[t[same].argmax()]
        moved = alt != b
        recent = base[alt]
        ready = (t[alt] + 32 <= t + 64) & np.isin(alt, h)
        mid = np.where(ready, early[alt], recent)
        with np.load(OUT / f"almandinevalue-{s}-local.npz") as f:
            k = np.searchsorted(i, f["idx"])
            np.testing.assert_array_equal(i[k], f["idx"])
            np.testing.assert_array_equal(z["kills"][i[k]], f["kills"])
            assert not moved[k].any() and ready[k].all()
            np.testing.assert_allclose(base[k], f["base"], atol=2.0e-8)
            np.testing.assert_allclose(mid[k], f["previous"], atol=2.0e-8)
            add = {}
            for name in ("revised", "damage", "from_kill", "direct_shift"):
                add[name] = mid.copy()
                add[name][k] = f[name]
        candidates = dict(chain=base, latest=recent, previous=mid, **add)
        uniq, idx = np.unique(r, return_inverse=True)
        for scope, g in dict(all=b, first=first(r, t, -b), equal=b, updates=k).items():
            stat = bootstrap(d, uniq if scope == "equal" else r[g])
            for name, v in candidates.items():
                for loss in ("brier", "log"):

                    def value(p, y=y, g=g, loss=loss, idx=idx, scope=scope):
                        q = np.where(y > 0, p, 1 - p)
                        x = -np.log(q.clip(1.0e-7)) if loss == "log" else (1 - q) ** 2
                        if scope == "equal":
                            return np.bincount(idx, x) / np.bincount(idx)
                        return x[g]

                    if name == "revised":
                        continue
                    prior = value(v)
                    current = value(add["revised"])
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            ref=name,
                            half=ready[g].sum(),
                            metric=loss,
                            n=len(prior),
                            clocks=len(g),
                            updates=np.isin(g, k).sum(),
                            replaced=moved[g].sum(),
                            base=prior.mean(),
                            score=current.mean(),
                            **stat(prior - current),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "almandineaudit.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and split=='strict' and metric=='brier'").to_string(index=False))


if __name__ == "__main__":
    main()
