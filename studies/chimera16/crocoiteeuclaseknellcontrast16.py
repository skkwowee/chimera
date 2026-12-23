"""Transfer the predicted attacker and victim death contrast to the original three-second reads."""

import numpy as np
import pandas as pd
from crocoiteeuclasejoltwin16 import V
from crocoiteeuclaseknellanswer16 import OUT, SPLITS, data, store
from crocoiteeuclaseknellprice16 import load, load_data
from crocoiteeuclaseknellscore16 import jolt, losses, score, units


def main():
    b, d, v = data()
    _, z, _, _ = load()
    f, _ = load_data()
    ids, r = np.unique(v["r"], return_inverse=True)
    groups = units(dict(r=ids), r, dict(all=r >= 0))
    y = np.c_[v["label"] == 3, v["targets"][:, :2]]
    u = b["s"]
    keys = v["r"] * 10**7 + v["read"]
    cur = z["r"][u].astype(np.int64) * 10**7 + z["t"][u] + 224
    i = np.searchsorted(keys, cur).clip(max=len(keys) - 1)
    eligible = keys[i] == cur
    match = eligible & f["keep"]
    q = np.flatnonzero(match)
    ids, r = np.unique(z["r"][u], return_inverse=True)
    assess = units(dict(r=ids), r, dict(all=f["keep"], contact=match))
    print(match.sum(), len(np.unique(ids[r[match]])))
    g, h = v["g"][i], v["v"][i]
    rows = []
    with (
        np.load(store("risk")) as risk,
        np.load(store("price")) as price,
        np.load(jolt("roll")) as net,
        np.load(store("pulse")) as prev,
    ):
        for split in SPLITS:
            k = split + "_"
            vals = {name[len(k) :]: (risk[name] - y) ** 2 for name in risk if name.startswith(k)}
            vals["ridge"] = (prev[k + "watch250"][:, [3, 11, 12]] - y) ** 2
            for ref in ("visible100",):
                score(rows, d, groups, split, "binary", vals, ["ally", "victim", "shooter"], ref)
            key = k + "guard_roundHalf_"
            loss = (net[key + "first"] + net[key + "second"]) @ np.eye(10)[V]
            joint = price[k + "joint"]
            base = (joint * net[key + "law"]).sum(1)
            sign = np.where(g < 5, 1.0, -1.0)

            def costs(pred, ph, pg):
                a = np.zeros((len(pred), 3))
                a[q, :2] = (np.c_[ph[q], pg[q]] - y[i[q], 1:]) ** 2
                a[q, 2] = ((ph[q] - pg[q]) - (y[i[q], 1] - y[i[q], 2])) ** 2
                return np.c_[a, losses(b["win"], pred)]

            a, beta = loss[np.arange(len(g)), h], loss[np.arange(len(g)), g]
            vals = {"base": costs(base, a, beta)}
            scale = 0.5 * (joint[:, 2] - joint[:, 1])
            for name in ("visible100", "range100", "age100", "other100", "watch100"):
                p = risk[k + name][i]
                for alpha in (1, 0.5):
                    ph = a + alpha * (p[:, 1] - a)
                    pg = beta + alpha * (p[:, 2] - beta)
                    change = sign * scale * ((ph - pg) - (a - beta))
                    pred = np.where(eligible, base + change, base).clip(1e-5, 1 - 1e-5)
                    vals[name + ("Half" if alpha < 1 else "")] = costs(pred, ph, pg)
            for ref in ("visible100Half", "visible100"):
                score(
                    rows,
                    d,
                    {"contact": assess["contact"]},
                    split,
                    "bridge",
                    vals,
                    ["victim", "shooter", "net", "win", "log"],
                    ref,
                )
                score(
                    rows,
                    d,
                    {"all": assess["all"]},
                    split,
                    "global",
                    {k: x[:, 3:] for k, x in vals.items()},
                    ["win", "log"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseknellcontrast.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
