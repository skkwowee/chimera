"""Plant timing and win value for site forecasts. First alerts
per round, highest p on simultaneous crossings. Examples select the
highest forecast success and false alarm. No spatial identities
from a future plant are used. All examples are spectator-only.
"""

import numpy as np
import pandas as pd
from crocoiteaidarmor16 import designs
from crocoiteaidscore16 import data, g, groups, m, price, truth
from crocoitebuynet16 import FILE as ROSTER
from crocoitebuysite16 import FILE, target
from crocoitescore16 import e
from johannseniteaudit16 import slot


def main():
    d, z, bank = data(FILE)
    lag = target(z)
    y = d.win.to_numpy()[z["r"]]
    label = np.c_[y, lag <= 768, y]
    x = designs(z)["armed"]
    delta = truth(z)[1]
    units = groups(z)
    rows = []
    with np.load(ROSTER) as f:
        for k in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cost, _ = price(x, y, delta, cv)
            roster = (cost * f[split + "_combined"][:, 10:21]).sum(1)
            p = {k.removeprefix(split + "_"): v for k, v in bank.items() if k.startswith(split + "_")}
            for k, v in p.items():
                if k == "direct":
                    continue
                for cut in (0.35, 0.5, 0.7):
                    idx = e.first_crossing(z, v[:, 1], cut)
                    hit = idx[lag[idx] <= 768]
                    if not len(idx):
                        continue
                    rows.append(
                        dict(
                            panel="first",
                            split=split,
                            scope="round",
                            design=k,
                            endpoint="plant",
                            cut=cut,
                            n=len(idx),
                            eligible=len(np.unique(z["r"])),
                            hits=len(hit),
                            forecast=v[idx, 1].mean(),
                            observed=len(hit) / len(idx),
                            median_s=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                        )
                    )
                    if k == "route" and cut == 0.5 and split == "strict":
                        for keep in (lag[idx] <= 768, lag[idx] > 768):
                            if not keep.any():
                                continue
                            i = idx[keep][v[idx[keep], 1].argmax()]
                            r = d.iloc[z["r"][i]]
                            print(
                                r.demo, r["round"], z["t"][i], slot(z["i"][i]), slot(z["j"][i]), v[i], lag[i] / 64, y[i]
                            )
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                err = {k: reduce((v - label) ** 2) for k, v in p.items() if k != "direct"}
                for k, v in err.items():
                    if k != "route":
                        g.summarize(
                            rows, meta, "brier", split, scope, k + "_vs_route", ["win", "plant", "mix"], v, err["route"]
                        )
                values = dict(
                    direct=p["direct"][:, 0],
                    joint=p["route"][:, 0],
                    mix=p["route"][:, 2],
                    roster=roster,
                    blend=(roster + p["route"][:, 0]) / 2,
                )
                w = {k: reduce(((v - y) ** 2)[:, None]) for k, v in values.items()}
                for k, v in w.items():
                    if k != "roster":
                        g.summarize(rows, meta, "value", split, scope, k + "_vs_roster", ["win"], v, w["roster"])
                g.summarize(rows, meta, "value", split, scope, "direct_vs_joint", ["win"], w["direct"], w["joint"])
                if scope == "round":
                    print(
                        split,
                        {k: v.mean(0).round(6).tolist() for k, v in err.items()},
                        {k: round(float(v.mean()), 6) for k, v in w.items()},
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebuyview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
