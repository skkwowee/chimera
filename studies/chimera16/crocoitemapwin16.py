"""Reprice combat and objective branches on the same development cohort."""

import numpy as np
import pandas as pd
from crocoitemapcarrier16 import features, fit, setup
from crocoitemapsitenet16 import FILE, cohort, development, eligible, g, sample
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, price, updated
from crocoiterelaychain16 import FILE as CHAIN
from crocoiterelaychain16 import targets


def main():
    z = sample()
    d = development()[0]
    b, units, _, lag = setup(z)
    xx = features(d, z)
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
            for key in ("route", "full", "swap", "noselect"):
                inputs = xx[key]
                direct_site = fit(inputs, y, cv)
                p = fit(inputs, (lag <= 768).astype(float), cv)
                pred[key + "_direct"] = direct_site
                pred[key + "_branch"] = (1 - p) * w[:, 0] + p * w[:, 1]
                pred[key + "_adjust"] = (prior + pred[key + "_branch"] - direct).clip(0, 1)
                # Add the same short-term trade and margin correction to a carrier-aware model.
                pred[key] = (prior + direct_site - direct).clip(0, 1)
                if key == "full":
                    w2 = branch(inputs, y, np.ones(len(y)), (lag <= 768).astype(int), 2, cv)
                    pred["conditional"] = (prior + (1 - p) * w2[:, 0] + p * w2[:, 1] - direct).clip(0, 1)
                    margin2, _ = price(inputs, y, margin, cv)
                    v2 = branch(inputs, y, sign, code, 3, cv)
                    pred["refit"] = (
                        (h[split + "_full"][keep, :11] * margin2).sum(1)
                        + (np.c_[a[:, :2], a[:, 2:].sum(1)] * v2).sum(1)
                    ) / 2
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                err = {k: reduce(((val - y) ** 2)[:, None]) for k, val in pred.items()}
                for k, val in err.items():
                    if k != "full":
                        g.summarize(rows, meta, "conversion", split, scope, k + "_vs_full", ["win"], val, err["full"])
                if scope == "round":
                    print(split, {k: round(float(v.mean()), 7) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitemapwin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
