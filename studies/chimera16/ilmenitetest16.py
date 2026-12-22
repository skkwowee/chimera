"""Ilmenite. Compare crossfire to ordinary proximity and mutual aim.

Reuse the fold-specific casualty pricing and survivor aggregation
from ilmeniteprice16. Compare slot losses, joint counts and wins.
Only the ally and opposing message matrices differ. Spectator only.
"""

import numpy as np
import pandas as pd
from ilmenitecross16 import MAIN, OUT, SPLITS, TEST, load, path
from ilmeniteprice16 import bootstrap, counts, development, price
from ilmeniteprice16 import path as mutual


def main():
    z = load()
    y = z["ten_y"].astype(float)
    live = z["ten_live"]
    ally = np.arange(10)[None, :] // 5 == z["side"][:, None]
    d = development()[0]
    stat = bootstrap(d, z["r"])
    principal = (np.arange(10) == z["v"][:, None]) | (np.arange(10) == z["ten_k"][:, None])
    rows = []
    for s in SPLITS:
        truth, roll, bank = price(z, s, y, ally)
        losses = {}
        for k in ("graph",) + MAIN + (TEST if s == "strict" else ()):
            with np.load(mutual(s, k) if k == "graph" else path(s, k)) as f:
                for col in ("r", "tick", "v"):
                    np.testing.assert_array_equal(z[col], f[col])
                p = f["pred"].astype(float)
            if k != "action":
                bank["head_" + k] = p[:, -1]
            if k == "direct":
                continue
            q = p[:, :120].reshape(-1, 10, 12)
            v = counts(live, q[:, :, 2], z["side"])
            bank[k] = (roll * v).sum(1)
            scores = dict(counts=((truth - v) ** 2).sum(1))
            for name, j in dict(
                death=2, early=0, fire=3, hit=6, kill=7, secure=8, trade=9, safe=10, pair=2, rest=2
            ).items():
                if k == "death" and j != 2:
                    continue
                mask = live & (principal if name == "pair" else ~principal if name == "rest" else True)
                scores[name] = (((y[:, :, j] - q[:, :, j]) ** 2) * mask).sum(1) / mask.sum(1)
            losses[k] = scores
        for k, p in bank.items():
            losses.setdefault(k, {})["win"] = (p - z["win"]) ** 2
        for k, a in losses.items():
            if k == "cross":
                continue
            for name, v in a.items():
                b = losses["cross"][name]
                rows.append(
                    dict(
                        split=s,
                        scope="spectator",
                        ref=k,
                        metric=name,
                        n=len(v),
                        base=v.mean(),
                        score=b.mean(),
                        **stat(v - b),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "ilmenitetest.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and metric=='death'").to_string(index=False))


if __name__ == "__main__":
    main()
