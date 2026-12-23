"""Measure incremental damage forecasting gain from gun event histories."""

import numpy as np
import pandas as pd
from crocoitefirenet16 import FILE as OLD
from crocoitefirenet16 import reports
from crocoitefirepulse16 import FILE
from crocoitescore16 import development, g, labels, local, m, read, risks, scopes


def arms(bank, split, old):
    names = ["full", "base", "hit", "direct", "survival"]
    if split == "strict":
        names += ["delay", "wrong", "team", "shot"]
    p = {name: bank[split + "_" + name] for name in names}
    p["prior"] = old[split + "_full"]
    return p


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    meta = d.iloc[b["r"]].reset_index(drop=True)
    y, _, a, h = labels(z, bank)
    shot, o, u = reports(z, bank, "full")
    rows = []
    with np.load(OLD) as old:
        for k in ("r", "t", "u", "ix", "player", "helper", "rival"):
            np.testing.assert_array_equal(bank[k], old[k])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for task, goal, pred in [
                ("damage", y, arms(bank, split, old)),
                ("fire", shot, dict(base=bank[split + "_barereport"], full=bank[split + "_report"])),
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
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefirerecency.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
