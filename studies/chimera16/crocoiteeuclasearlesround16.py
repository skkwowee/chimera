"""Compare substitutions against untouched Warp and matched removal of its casualty correction."""

import numpy as np
import pandas as pd
from crocoiteeuclasearlesfit16 import data, folds, path, read
from crocoiteeuclasearleswarp16 import correction
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, n, f = data()
    z = read("price", path)
    parts = correction()
    rows = []
    summary = []
    r = n["r"]
    y = z["y"]
    weight = 1 / np.bincount(r)[r]

    def mean(x):
        return np.average(x, weights=weight)

    for k, _, _ in folds(b, src):
        delta, apply = parts(k)
        for mode in ["victim", "firearm", "trade"]:
            shifts = {key[len(k + mode) :]: v - z[k + "now"] for key, v in z.items() if key.startswith(k + mode)}
            shifts["poplin"] = z[k + "linedrift"] - z[k + "now"]
            shifts["remove"] = np.zeros_like(delta)
            for tag, x in shifts.items():
                adj = apply(delta + x) - apply(delta)
                cov = mean((delta - mean(delta)) * (x - mean(x)))
                summary.append(
                    dict(
                        split=k[:-1],
                        mode=mode,
                        tag=tag,
                        cov=cov,
                        rms=np.sqrt(mean(x * x)),
                        residual=mean((y - apply(delta)) * adj),
                        variance_cost=mean(adj**2),
                    )
                )
            for arm, old, new in [("replace", 0.0, 1.0), ("half", 0.5, 0.5), ("add", 1.0, 1.0), ("small", 1.0, 0.5)]:
                pred = {tag: apply(old * delta + new * x) for tag, x in shifts.items()}
                pred["warp"] = apply(delta)
                losses = {tag: ((p - y) ** 2)[:, None] for tag, p in pred.items()}
                tests = [(tag, "warp") for tag in shifts] + [
                    ("both", tag) for tag in ["remove", "oxford", "main", "wrong", "poplin", "tartan"]
                ]
                if old == 1:
                    tests = [t for t in tests if "remove" not in t]
                for scope, mask in [("all", r >= 0), ("multiple", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
                    compare(rows, d, r, mask, 0, scope, k[:-1], losses, tests, [mode + arm])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearlesround.csv", index=False, float_format="%.10f")
    pd.DataFrame(summary).to_csv(OUT / "crocoiteeuclasearlesalignment.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
