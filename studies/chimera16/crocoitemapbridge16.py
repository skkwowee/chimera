"""Reprice combat and objective branches on the same development cohort."""

import numpy as np
import pandas as pd
from crocoitemapscore16 import setup
from crocoitemapsitenet16 import FILE, cohort, development, eligible, g, sample
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, price, updated
from crocoiterelaychain16 import FILE as CHAIN
from crocoiterelaychain16 import targets


def main():
    z = sample()
    d = development()[0]
    b, units, _, lag = setup(z)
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
            pred = dict(prior=prior, direct=direct, direct_mix=(prior + direct) / 2, net=net[split + "_direct"][:, 0])
            pred["net_mix"] = (prior + pred["net"]) / 2
            for key in net.files:
                if not key.startswith(split + "_") or net[key].shape[1] < 3:
                    continue
                name = key.removeprefix(split + "_")
                p = net[key][:, 1]
                objective = (1 - p) * w[:, 0] + p * w[:, 1]
                pred[name] = (prior + objective) / 2
                if name == "full":
                    pred.update(
                        objective=objective,
                        shared=net[key][:, 0],
                        mixture=net[key][:, 2],
                        residual=(prior + objective - direct).clip(0, 1),
                    )
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                err = {k: reduce(((val - y) ** 2)[:, None]) for k, val in pred.items()}
                for k, val in err.items():
                    if k != "full":
                        g.summarize(rows, meta, "conversion", split, scope, k + "_vs_full", ["win"], val, err["full"])
                for k in ("direct", "shared"):
                    g.summarize(
                        rows, meta, "conversion", split, scope, k + "_vs_mixture", ["win"], err[k], err["mixture"]
                    )
                if scope == "round":
                    print(split, {k: round(float(v.mean()), 7) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitemapbridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
