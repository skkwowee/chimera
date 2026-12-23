"""Joint accuracy and conditional outcome diagnostics."""

import numpy as np
import pandas as pd
from crocoitespodumenescore16 import BRANCH, OUT, branch_cost, normalize, score, units
from crocoitespodumenescore16 import FILE as NET
from crocoitespodumenetree16 import FILE, development, sample, tensors


def models(a, b, split):
    key = split + "_"
    pp = {k[len(key) :]: normalize(a[k].astype(float)) for k in a.files if k.startswith(key)}
    for mode in ("full", "branches", "static"):
        pp["ind_" + mode] = normalize(b[key + mode][:, :5].astype(float))
    pp["trees"] = (pp["full"] + pp["replica"]) / 2
    pp["flats"] = (pp["flat"] + pp["flat2"]) / 2
    pp["pool"] = (pp["trees"] + pp["flats"]) / 2
    return pp


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(NET) as b:
        for k in ("q", "s", "j", "u", "y"):
            np.testing.assert_array_equal(a[k], b[k])
        q, s = a["q"], a["s"]
        y = a["y"]
        target, m = tensors(y)
        who = dict(r=z["r"][s])
        groups = units(who, q, dict(all=q >= 0, others=a["u"] != z["p"][s[q]]))
        for split in ("strict", "teams", "maps"):
            pp = models(a, b, split)
            costs = {k: branch_cost(y, p) for k, p in pp.items()}
            direct = b[split + "_direct"]
            for ref in ("full", "pool"):
                score(rows, d, groups, split, "joint_" + ref, costs, BRANCH, ref)
            score(
                rows,
                d,
                groups,
                split,
                "direct",
                {**{k: v[:, 2:] for k, v in costs.items()}, "direct": (y[:, 6:8] - direct[:, 6:8]) ** 2},
                BRANCH[2:],
                "direct",
            )
            for j, label in enumerate(("fight", "decisive", "win_duel", "returned")):
                sub = units(who, q, dict(eligible=m[:, j] > 0))
                errors = {}
                for k, p in pp.items():
                    hit, mask = tensors(p)
                    prob = hit[:, j] / mask[:, j].clip(1e-10)
                    errors[k] = (prob - target[:, j])[:, None] ** 2
                score(rows, d, sub, split, "conditional", errors, [label], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitespodumenecompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
