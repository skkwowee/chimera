"""Replace the Cant forecast, or just its conditional casualty shares or opening mass."""

import numpy as np
import pandas as pd
from crocoiteeuclasearlesfit16 import data, folds, path, read
from crocoiteeuclasearleswarp16 import correction, wane
from crocoiteeuclasesateentime16 import OUT, compare
from crocoiteeuclasewanelaw16 import S, losses


def main():
    b, d, src, n, f = data()
    z = read("bridge", path)
    fitted = read("direct", path)
    fitted.update(read("expand", path))
    parts = correction()
    price = read("price", wane)
    y = read("price", path)["y"]
    obs = losses(f, 128)
    hit = np.eye(9)[obs @ np.array([3, 1])]
    rows = []
    for k, _, _ in folds(b, src):
        delta, apply = parts(k)
        cost = price[k + "slack128"]
        direct = z[k + "cant"]
        models = {tag[len(k) :]: x for tag, x in z.items() if tag.startswith(k)}
        alt = models["diagonal"]

        def exchange(mass, shape):
            prob = shape[:, 1:] / shape[:, 1:].sum(1, keepdims=True)
            return np.c_[mass[:, 0], mass[:, 1:].sum(1, keepdims=True) * prob]

        models.update(mass=exchange(alt, direct), shape=exchange(direct, alt))
        plans = [
            ("diagonal", tag)
            for tag in ["cant", "tartan", "oxford", "main", "wrong", "trade", "time", "side", "event", "mass", "shape"]
        ] + [("mass", "cant"), ("shape", "cant")]
        models.update(
            {tag[len(k) :]: x for tag, x in fitted.items() if tag.startswith(k) and not tag.endswith(("wrong", "lag"))}
        )
        models["directlag"] = fitted[k + "lag"]
        models["misassigned"] = fitted[k + "wrong"]
        models["ensemble"] = (alt + models["corner"]) / 2
        plans.extend(
            [("diagonal", tag) for tag in ["rich", "view", "motion", "corner", "sound"]]
            + [
                ("motion", "view"),
                ("motion", "directlag"),
                ("motion", "misassigned"),
                ("corner", "motion"),
                ("sound", "swap"),
                ("ensemble", "cant"),
                ("ensemble", "diagonal"),
                ("corner", "cant"),
                ("expandedcorner", "corner"),
                ("expandedcorner", "expandedview"),
                ("diagonal", "expandedcorner"),
                ("diagonal", "expandedmotion"),
            ]
        )
        vals = {}
        for tag, x in models.items():
            adjust = ((x - direct) * cost).sum(1)
            diff = x - hit
            vals[tag] = np.c_[
                (diff**2).sum(1),
                diff[:, 0] ** 2,
                (diff @ (S[:, 0] - S[:, 1])) ** 2,
                (apply(delta + adjust) - y) ** 2,
                (apply(delta + adjust / 2) - y) ** 2,
                (apply(delta + adjust / 4) - y) ** 2,
            ]
        for scope, mask in [("all", y >= 0), ("multi", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(
                rows,
                d,
                n["r"],
                mask,
                0,
                scope,
                k[:-1],
                vals,
                plans,
                ["casualty", "event", "margin", "full", "half", "quarter"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearlesvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
