"""Compare conditional responses with symmetric marginal gun-contact risks.
Scored among the same exposed players. No response is a sixth category."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclaseexitgrid16 import PAIR
from crocoiteeuclasepeelresponse16 import FILE, MODES, NAMES, PAIRS, development, sample
from crocoiteeuclasepeeltiming16 import flags, limited


def gather(a, p, key):
    t = 4 * a["q"] + a["j"]
    index = 100 * (4 * p["q"] + p["j"]) + 10 * p["u"] + p["v"]
    keys = 100 * t[:, None] + 10 * a["mate"] + a["rival"][:, None]
    reverse = 100 * t[:, None] + a["mate"] + 10 * a["rival"][:, None]
    ok = a["aid"]
    pred = p[key + "full"]

    def lookup(k):
        i = np.searchsorted(index, k[ok])
        np.testing.assert_array_equal(index[i], k[ok])
        return pred[i]

    x, r = lookup(keys), lookup(reverse)
    pair = np.zeros((*ok.shape, 2))
    pair[ok] = (x[:, [3, 6]] + r[:, [4, 7]]) / 2
    mass = 1 - (1 - pair).prod(1)
    rates = pair / pair.sum(1, keepdims=True).clip(1e-12) * mass[:, None]
    return rates


def forecasts(a, p, f, key):
    pp = {k: f[key + k] for k in MODES}
    pp["pair"] = gather(a, p, key)
    pp["mix"] = (pp["pair"] + pp["full"][:, :, :2]) / 2
    return pp


def loss(p, y):
    occurrence = p.sum(1)
    label = y.sum(1)
    assert np.all(occurrence <= 1.00001)
    event = (occurrence - label) ** 2
    score = event + ((p - y) ** 2).sum(1)
    ll = -(np.log(p.clip(1e-10)) * y).sum(1) - (1 - label) * np.log((1 - occurrence).clip(1e-10))
    return np.c_[event, score, ll]


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as f, np.load(PAIRS) as a, np.load(PAIR) as p:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        plan = units(meta, q, dict(all=q >= 0, limited=limited(a), armed=flags(a)["armed"]))
        y = f["y"]
        for split in ("strict", "teams", "maps"):
            pp = forecasts(a, p, f, split + "_")
            for j in (0, 1):
                actual = y[:, :, j]
                ps = {k: x[:, :, j] for k, x in pp.items()}
                costs = {k: loss(v, actual) for k, v in ps.items()}
                score(rows, d, plan, split, NAMES[j], costs, ["event", "joint", "nll"], "full")
                score(
                    rows,
                    d,
                    plan,
                    split,
                    NAMES[j],
                    {k: costs[k] for k in ("mix", "pair")},
                    ["event", "joint", "nll"],
                    "pair",
                )
                identified = units(meta, q, dict(positive=actual.sum(1) > 0))
                rank = {}
                for k, v in ps.items():
                    best = v == v.max(1, keepdims=True)
                    rank[k] = (1 - (actual * best).sum(1) / best.sum(1))[:, None]
                score(rows, d, identified, split, NAMES[j], rank, ["source_error"], "full")
            tail = {
                k: (x[:, :, 2:].sum(1) - y[:, :, 2:].sum(1)) ** 2
                for k, x in pp.items()
                if k not in ("direct", "pair", "mix")
            }
            score(rows, d, {"all": plan["all"]}, split, "sequence", tail, NAMES[2:], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepeelcompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
