"""Which predicted two-second exchanges supply the identity effect?"""

import numpy as np
import pandas as pd
from crocoiteeuclasejadeeval16 import BITS, MASK, OUT, PRED, SHAPE, SPLITS, fit, load, losses, m, score, terms
from crocoiteeuclasejadescale16 import shift


def main():
    b, z, d, plan = load()
    live = b["alive"]
    idx = np.arange(len(live))
    size = live.reshape(-1, 2, 5).sum(2)
    even = size[:, 0] == size[:, 1]
    rows = []
    with np.load(MASK) as a, np.load(SHAPE) as sh, np.load(PRED) as prev:
        n, mask = a["n"], a["m"]
        count = BITS[mask].reshape(-1, 2, 5).sum(2)
        c = terms(size[n], count, b["state"][n, 0], "count")
        obs = np.searchsorted(n * 1024 + mask, idx * 1024 + b["y"].any(2) @ (1 << np.arange(10)))
        wide = sh["wide"]
        multiple = count.sum(1) > 1
        exchange = count.min(1) > 0
        killer = b["killer"][n] // 5
        previous_lost = count[np.arange(len(n)), killer] > 0
        for split in SPLITS:
            w = a[split + "_instant"]
            delta = w - a[split + "_uniform"]
            base = prev[split + "_base"]
            p = fit(b, split, wide, obs, np.zeros((len(live), 0)))
            v = m.expit(p[n, 0] + np.einsum("ij,ij->i", c, p[n, 1:4]) + np.einsum("ij,ij->i", wide, p[n, 4:]))
            effect = v * delta

            def pool(sel, effect=effect):
                return np.bincount(n, weights=effect * sel, minlength=len(live))

            total = pool(1)
            np.testing.assert_allclose((base + total).clip(0, 1), prev[split + "_agate"], atol=1e-8)
            vals = {"base": base}
            for key, u in dict(
                scaled=total,
                single=pool(~multiple),
                multi=pool(multiple),
                exchange=pool(exchange),
                same=pool(multiple & ~exchange),
                answer=pool(previous_lost & ~multiple),
                extend=pool(~previous_lost & ~multiple),
                even=total * even,
                uneven=total * ~even,
                no_clutch=total * (size.min(1) > 1),
                dense=total * (size.sum(1) >= 8),
                sparse=total * (size.sum(1) < 8),
                split=total * np.where(even, 1.25, 0.5),
                late=total * np.where(size.sum(1) >= 8, 0.5, 1.25),
            ).items():
                vals[key] = shift(base, base + u, base, 4)
            costs = {j: losses(b["win"], v) for j, v in vals.items()}
            for ref in ("scaled", "base"):
                score(rows, d, {"all": plan["all"]}, split, "parts", costs, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejadeparts.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
