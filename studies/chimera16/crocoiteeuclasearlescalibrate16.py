"""Fixed event odds slopes with conditional counts held unchanged. No validation tuning."""

import numpy as np
import pandas as pd
from crocoiteeuclasearlesfit16 import data, folds, path, read
from crocoiteeuclasearleswarp16 import correction, wane
from crocoiteeuclasesateentime16 import OUT, compare
from crocoiteeuclasewanelaw16 import losses
from scipy.special import expit, logit


def main():
    b, d, src, n, f = data()
    z = read("bridge", path)
    y = read("price", path)["y"]
    price = read("price", wane)
    parts = correction()
    hit = np.eye(9)[losses(f, 128) @ np.array([3, 1])]
    rows = []
    for k, _, _ in folds(b, src):
        delta, apply = parts(k)
        cost = price[k + "slack128"]
        base = z[k + "cant"]
        cur = z[k + "diagonal"]
        prob = 1 - cur[:, 0]
        log = logit(prob.clip(1e-7, 1 - 1e-7))
        vals = {}
        for name, x in [
            ("flat", 0.8 * log),
            ("mild", 1.15 * log),
            ("steep", 1.3 * log),
            ("shift", 1.15 * log + 0.2),
            ("up", log + 0.2),
            ("raw", log),
            ("cant", log),
        ]:
            p = expit(x)
            new = np.c_[1 - p, cur[:, 1:] * (p / prob)[:, None]] if name != "cant" else base
            change = ((new - base) * cost).sum(1)
            vals[name] = np.c_[
                ((new - hit) ** 2).sum(1), (new[:, 0] - hit[:, 0]) ** 2, (apply(delta + 0.5 * change) - y) ** 2
            ]
        tests = [(name, ref) for name in vals for ref in ["raw", "cant"] if name not in [ref, "cant"]]
        compare(rows, d, n["r"], y >= 0, 0, "all", k[:-1], vals, tests, ["casualty", "event", "round"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearlescalibrate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
