"""Transfer only absolute margin probabilities while preserving the original
probability difference within each sign pair, clipped for feasibility."""

import numpy as np
import pandas as pd
from crocoiteeuclasekyaniteeval16 import BOARD, OUT, SPLITS, load, score, shot, targets


def combine(a, c, relative=False):
    total = (a + a[:, ::-1]) / 2
    odd = (c - c[:, ::-1]) / 2
    share = np.divide(c, c + c[:, ::-1], out=np.full_like(c, 0.5), where=(c + c[:, ::-1]) > 0)
    # Preserve structural zeros when only one sign is possible.
    clipped = total + odd.clip(-total, total)
    out = np.where(relative | (c == 0) | (c[:, ::-1] == 0), 2 * total * share, clipped)
    assert not out[c == 0].any()
    np.testing.assert_allclose(out + out[:, ::-1], 2 * total, atol=1e-12)
    np.testing.assert_allclose(out.sum(1), 1, atol=1e-9)
    assert out.min() >= 0
    return out


def main():
    b, z, d, plan = load()
    y = targets(b)[1]
    rows = []
    with np.load(BOARD) as f, np.load(shot.FILE) as a:
        for split in SPLITS:
            key = split + "_"
            base = a[key + "zero"][:, 10:21]
            full = a[key + "shot"][:, 10:21]
            np.testing.assert_allclose(combine(base, base), base, atol=1e-12)
            bank = dict(
                base=base,
                full=full,
                fold=combine(full, base),
                ratio=combine(full, base, True),
                reverse=combine(base, full),
            )
            for name in ["step", "stale", "wrong", "target", "gun", "count"]:
                bank[name] = combine(a[key + name][:, 10:21], base)
            for panel in ("base", "pair"):
                costs = {}
                for k, x in bank.items():
                    p = (x * f[key + panel + "_table"]).sum(1)
                    costs[k] = np.c_[
                        ((x - y) ** 2).sum(1),
                        -np.log((x * y).sum(1).clip(min=1e-12)),
                        (p - b["win"]) ** 2,
                        ((x - y) @ np.arange(-5, 6)) ** 2,
                    ]
                    if panel == "base":
                        print(split, k, ((x * y).sum(1) == 0).sum(), flush=True)
                for ref in ["base", "fold"]:
                    score(rows, d, {"all": plan["all"]}, split, panel, costs, ["pmf", "log", "win", "swing"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekyanitefold.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
