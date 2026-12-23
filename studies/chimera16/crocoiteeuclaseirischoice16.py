"""Compare named retrieval at fixed absolute deadline, including no pickup."""

import numpy as np
import pandas as pd
from crocoiteeuclaseirischase16 import FILE, OUT, SPLITS, data
from crocoiteeuclasejadeeval16 import losses, score
from crocoitefeedscore16 import first, units


def main():
    b, z, d, active, path = data()
    s = path["s"]
    rows = []
    calls = []
    with np.load(FILE) as f:
        for h in (0, 16, 32):
            k = str(h) + "_"
            ix = f[k + "ix"]
            live = f[k + "live"]
            y = f[k + "y"]
            yes = y.any(1)
            lag = path["lag"][ix] - h
            t = z["t"][s[ix]] + h
            age = path["age"][ix]
            ids, r = np.unique(z["r"][s[ix]], return_inverse=True)
            plan = units(dict(r=ids), r, dict(all=r >= 0, fresh=age == 0, prior=age > 0))
            known = units(dict(r=ids), r, dict(multiple=yes & (live.sum(1) >= 2)))
            for split in SPLITS:
                key = k + split + "_"
                pred = {name[len(key) :]: f[name] for name in f if name.startswith(key)}
                if h:
                    prior = f["0_" + split + "_move"][np.searchsorted(f["0_ix"], ix)]
                    np.testing.assert_array_equal(ix, f["0_ix"][np.searchsorted(f["0_ix"], ix)])
                    pred["frozen"] = prior * live
                prob = pred["move"].sum(1, keepdims=True)
                pred["uniform"] = live * prob / live.sum(1, keepdims=True)
                nearest = np.where(live, path["line"][ix, np.searchsorted(z["off"], h), :5], np.inf).argmin(1)
                pred["nearest"] = np.eye(5)[nearest] * prob
                val = {}
                rank = {}
                for name, p in pred.items():
                    assert not p[~live].any()
                    mass = p.sum(1)
                    assert (mass <= 1 + 1e-8).all()
                    val[name] = np.c_[
                        ((p - y) ** 2).sum(1),
                        losses(yes.astype(float), mass),
                        -np.log(np.where(yes, (p * y).sum(1), 1 - mass).clip(1e-10)),
                    ]
                    pick = p.argmax(1)
                    hit = y[np.arange(len(p)), pick]
                    rank[name] = np.c_[1.0 - hit]
                    if name not in ("move", "face", "contact"):
                        continue
                    for cut in (0.25, 0.45, 0.65, 0.8):
                        risk = p.max(1)
                        call = first(r, t, risk >= cut, risk)
                        if not len(call):
                            continue
                        good = call[hit[call]]
                        wrong = call[yes[call] & ~hit[call]]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                h=h,
                                cut=cut,
                                rounds=len(ids),
                                calls=len(call),
                                mean=risk[call].mean(),
                                hits=len(good),
                                wrong=len(wrong),
                                quiet=(~yes[call]).sum(),
                                lead_ms=np.median(lag[good]) * 1000 / 64 if len(good) else np.nan,
                            )
                        )
                        if split == "strict" and h == 32 and name == "move" and cut == 0.65:
                            for a in list(good[:1]) + list(wrong[:1]) + list(call[~yes[call]][:1]):
                                print(ids[r[a]], t[a], age[a], pick[a], risk[a], path["slot"][ix[a]], lag[a])
                score(rows, d, plan, split, "pickup" + str(h), val, ["actor", "any", "binary_log", "joint_log"], "move")
                score(rows, d, known, split, "pick" + str(h), rank, ["error"], "move")
    for key, table in [("choice", rows), ("calls", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclaseiris" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
