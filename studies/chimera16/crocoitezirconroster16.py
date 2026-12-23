"""Map ordered duel probabilities to exact death sets. Reassign
only exact doubles, leaving every side-count probability unchanged."""

import numpy as np
import pandas as pd
from crocoitegarnetassign16 import BITS, FREQ, assign, fuse
from crocoiteopalvalue16 import LAW, MASK
from crocoitezirconscore16 import (
    FIELD,
    FILE,
    NET,
    OUT,
    PEEK,
    TABLE,
    decode,
    development,
    edges,
    forecast,
    project,
    rotate,
    sample,
    score,
    units,
)


def doubles(edge, i, e, live, base, wrong=False):
    _, w = edges()
    n = len(live)
    m = np.zeros((n, 10, 10))
    for k in range(10):
        take = w[e] == k
        dist = edge[take] @ np.eye(10)[w]
        np.add.at(m[:, k], i[take], dist)
    m += m.transpose(0, 2, 1).copy()
    a, b = np.triu_indices(10, 1)
    if wrong:
        perm = rotate(live)
        m = m[np.arange(n)[:, None, None], perm[:, :, None], perm[:, None, :]]
    result = base.copy()
    for count in range(3):
        mask = ((a < 5).astype(int) + (b < 5)) == count
        col = (1 << a[mask]) + (1 << b[mask])
        weight = m[:, a[mask], b[mask]]
        norm = weight.sum(1, keepdims=True)
        result[:, col] = np.where(
            norm > 1e-12, base[:, col].sum(1, keepdims=True) * weight / norm.clip(1e-12), base[:, col]
        )
    np.testing.assert_allclose(result @ FREQ, base @ FREQ, atol=1e-7)
    assert (result @ BITS)[~live].max() < 1e-7
    return result


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(FILE) as f,
        np.load(FIELD) as field,
        np.load(NET) as net,
        np.load(PEEK) as peek,
        np.load(TABLE) as bank,
        np.load(MASK) as b,
        np.load(LAW) as model,
    ):
        s = f["s"]
        ix = np.searchsorted(bank["s"], s)
        for h in (bank["s"][ix], b["s"], model["s"]):
            np.testing.assert_array_equal(s, h)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        live = b["live"]
        actual = b["y"][:, :, 0]
        truth = (actual @ 2 ** np.arange(10)).astype(int)
        plan = units(dict(r=ids), r, dict(all=s >= 0, clear=z["view"][s, 7].any((1, 2))))
        for split in ("strict", "teams", "maps"):
            v, i, e, mass, group, make = forecast(z, f, field, net, peek, split)
            law = model[split + "_fresh"].astype(float)
            law[live.sum(1)[:, None] == BITS.sum(1)] = 0
            law /= law.sum(1, keepdims=True)
            costs = {}

            def evaluate(name, p, costs=costs):
                hit = p[np.arange(len(s)), truth]
                risk = p @ BITS
                count = p @ FREQ
                costs[name] = np.c_[
                    1 - 2 * hit + (p**2).sum(1),
                    -np.log(hit.clip(1e-12)),
                    ((risk - actual) ** 2).sum(1) / live.sum(1),
                    ((count - FREQ[truth]) ** 2).sum(1),
                ]

            for mode in ("transfer", "full", "static", "blend"):
                edge, _, raw = decode(v, i, e, mass, group, make(mode))
                path = project(raw, f["feed"])["path"]
                single = assign(fuse(law, path, f["feed"], bank["illegal"][ix]), raw, live, "single")
                evaluate(mode, single)
                evaluate(mode + "two", doubles(edge, i, e, live, single))
                if mode == "full":
                    evaluate("wrong", doubles(edge, i, e, live, single, True))
            for ref in ("full", "fulltwo"):
                score(rows, d, plan, split, "board", costs, ["exact", "log", "player", "count"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitezirconroster.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
