"""Reprice combat and objective branches on the same development cohort."""

import numpy as np
import pandas as pd
from crocoitemapclock16 import FILE
from crocoitemapscore16 import e, setup
from crocoitemapsitenet16 import cohort, development, eligible, g, sample
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, price, updated
from crocoiterelaychain16 import FILE as CHAIN
from crocoiterelaychain16 import targets


def main():
    z = sample()
    d = development()[0]
    b, units, free, lag = setup(z)
    keep = cohort(z)[eligible(z)]
    x = updated(d, z)[cohort(z)]
    y = d.win.to_numpy()[b["r"]].astype(float)
    sign = np.where(b["j"] < 5, 1.0, -1.0)
    code = targets(z)[keep].argmax(1).clip(0, 2)
    margin = MARGIN[deaths(z)][keep]
    rows = []
    with np.load(FILE) as net, np.load(CHAIN) as f, np.load(LAW) as h:
        for key in b:
            np.testing.assert_array_equal(net[key], b[key])
            for bank in (f, h):
                np.testing.assert_array_equal(bank[key][keep], b[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            cost, direct = price(x, y, margin, cv)
            all_players = (h[split + "_full"][keep, :11] * cost).sum(1)
            v = branch(x, y, sign, code, 3, cv)
            a = f[split + "_full"][keep]
            trade = (np.c_[a[:, :2], a[:, 2:].sum(1)] * v).sum(1)
            prior = (all_players + trade) / 2
            w = branch(x, y, np.ones(len(y)), (lag <= 768).astype(int), 2, cv)
            pred = dict(prior=prior, direct=direct)
            for name in ("binary", "timing", "route", "swap", "hazard"):
                p = net[split + "_" + name]
                value = (1 - p) * w[:, 0] + p * w[:, 1]
                pred[name] = (prior + value - direct).clip(0, 1)
                pred[name + "_mix"] = (prior + value) / 2
                if name != "timing":
                    continue
                for cut in (0.6, 0.7, 0.8):
                    sel = e.first_crossing(b, np.where(free, p, -1), cut)
                    if not len(sel):
                        continue
                    for group, mask in [
                        ("hit", lag[sel] <= 768),
                        ("late", (lag[sel] > 768) & (lag[sel] <= 1280)),
                        ("miss", lag[sel] > 1280),
                    ]:
                        q = sel[mask]
                        if not len(q):
                            continue
                        rows.append(
                            dict(
                                panel="outcome",
                                split=split,
                                scope="unselected",
                                design=group,
                                cut=cut,
                                n=len(q),
                                prior=prior[q].mean(),
                                win=y[q].mean(),
                                priced=pred[name][q].mean(),
                                forecast=p[q].mean(),
                            )
                        )
                        if split == "strict" and cut == 0.7:
                            for j in q[:4]:
                                info = d.iloc[b["r"][j]]
                                print(
                                    group,
                                    info.demo,
                                    info["round"],
                                    b["t"][j] + 16,
                                    round(p[j], 4),
                                    lag[j] / 64,
                                    y[j],
                                    round(prior[j], 4),
                                )
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                err = {k: reduce(((val - y) ** 2)[:, None]) for k, val in pred.items()}
                for k, val in err.items():
                    if k != "timing":
                        g.summarize(
                            rows, meta, "conversion", split, scope, k + "_vs_timing", ["win"], val, err["timing"]
                        )
                if scope == "round":
                    print(split, {k: round(float(v.mean()), 7) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitemapconvert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
