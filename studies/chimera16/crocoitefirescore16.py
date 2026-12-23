"""First firearm reports and damage. Count missing reports before
testing a restrictive timing mask. Score all observations."""

import numpy as np
import pandas as pd
from crocoiteequip16 import FILE as OLD
from crocoitefirenet16 import FILE, reports
from crocoitescore16 import development, g, labels, local, m, read, risks, scopes, separate


def allowed():
    a, b = np.indices((3, 3)).reshape(2, -1)

    def possible(u):
        return (u[None, :] == 0) | ((u[:, None] > 0) & (u[:, None] <= u[None, :]))

    return possible(a) & possible(b)


def restrict(p):
    x = p * allowed()
    return x / x.sum(2, keepdims=True).clip(1e-30)


def arms(bank, split, old):
    def get(k):
        return bank[split + "_" + k]

    s = get("report")
    c = get("given")
    p = {k: get(k) for k in ["full", "survival", "direct", "base"]}
    if split == "strict":
        p.update({k: get(k) for k in ["wrong", "late"]})
    p["independent"] = (separate(s)[:, :, None] * c).sum(1)
    p["mask"] = (s[:, :, None] * restrict(c)).sum(1)
    p["prior"] = old[split + "_weapons"]
    p["mix"] = (p["survival"] + p["full"]) / 2
    return p


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    meta = d.iloc[b["r"]].reset_index(drop=True)
    y, _, a, h = labels(z, bank)
    shot, o, u = reports(z, bank, "full")
    print(
        "missing or late reports", ((a < o) & (a <= 64)).sum(), ((h < u) & (h <= 64)).sum(), (~allowed()[shot, y]).sum()
    )
    rows = []
    with np.load(OLD) as old:
        for k in ("r", "t", "u", "ix", "player", "helper", "rival"):
            np.testing.assert_array_equal(bank[k], old[k])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for task, goal, pred in [
                ("damage", y, arms(bank, split, old)),
                (
                    "fire",
                    shot,
                    dict(
                        base=bank[split + "_barereport"],
                        full=bank[split + "_report"],
                        independent=separate(bank[split + "_report"]),
                    ),
                ),
            ]:
                target = np.eye(9)[goal]
                actual = risks(target)
                err = {k: np.c_[((p - target) ** 2).sum(1), (risks(p) - actual) ** 2] for k, p in pred.items()}
                print(split, task, {k: round(float(v[:, 0].mean()), 6) for k, v in err.items()})
                for scope, i in scopes(b, bank).items():
                    for k in err:
                        if k != "full":
                            g.summarize(
                                rows,
                                meta.iloc[i],
                                task,
                                split,
                                scope,
                                k + "_vs_full",
                                [
                                    "joint",
                                    "rival",
                                    "helper",
                                    "both",
                                    "only_helper",
                                    "only_rival",
                                    "helper_first",
                                    "rival_first",
                                ],
                                err[k][i],
                                err["full"][i],
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefirescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
