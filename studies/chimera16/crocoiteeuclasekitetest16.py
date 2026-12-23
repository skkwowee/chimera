"""Round-weighted targeting scores and chronological spectator alerts."""

import numpy as np
import pandas as pd
from crocoiteeuclasejadeeval16 import losses, score
from crocoiteeuclasekiteassist16 import FILE
from crocoiteeuclasekitecue16 import FILE as CUE
from crocoiteeuclasekitepair16 import FILE as PAIR
from crocoiteeuclasekitepair16 import OUT, SPLITS, load
from crocoitefeedscore16 import first, units


def main():
    z, y, sight, d = load()
    ids, r = np.unique(z["r"], return_inverse=True)
    t = z["t"]
    assert np.isin(ids, d.groupby(["series", "demo", "round"]).head(1).index).all()
    assert np.unique(np.c_[z["r"], t], axis=0).shape[0] == len(t)
    rows = []
    calls = []
    with np.load(FILE) as a, np.load(PAIR) as bank, np.load(CUE) as f:
        q, j, label = a["r"], a["j"], a["label"]
        target = y["hurt"][:, None] & (np.arange(5) == y["first"][:, None])
        facing = sight[q, 3, j + 5, z["w"][q], 0]
        plan = units(dict(r=ids), r[q], dict(all=q >= 0, line=facing, other=~facing))
        carrier = units(dict(r=ids), r, dict(all=r >= 0))
        for split in SPLITS:
            k = split + "_"
            pred = {key[len(k) :]: f[key] for key in f if key.startswith(k)}
            pred["direct"] = bank[k + "hurt_direct"]
            cost = {
                name: np.c_[((v - target) ** 2).sum(1), losses(y["hurt"].astype(float), v.sum(1))]
                for name, v in pred.items()
            }
            score(rows, d, carrier, split, "cue", cost, ["actor", "any", "log"], "direct")
            pred = {key[len(k) :]: a[key] for key in a if key.startswith(k)}
            cost = {name: losses(label.astype(float), p) for name, p in pred.items()}
            score(rows, d, plan, split, "assist", cost, ["support", "log"], "full")
            for name in ("full", "wrong", "cue"):
                risk = pred[name]
                for cut in (0.1, 0.2, 0.35, 0.5):
                    call = first(r[q], t[q], risk >= cut, risk)
                    if not len(call):
                        continue
                    hit = call[label[call]]
                    miss = call[~label[call]]
                    lag = y["ally"][q[hit], j[hit]]
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            cut=cut,
                            n=len(call),
                            mean=risk[call].mean(),
                            hits=len(hit),
                            false=len(miss),
                            lead_ms=np.median(lag) * 1000 / 64 if len(hit) else np.nan,
                            carrier_hit=y["hurt"][q[hit]].sum(),
                        )
                    )
                    if name == "full" and cut == 0.2 and split == "strict":
                        for i in [*hit[:1], *miss[:1]]:
                            h = q[i]
                            print(
                                ids[r[h]], t[h], z["w"][h], 5 + j[i], risk[i], y["ally"][h, j[i]], y["damage"][h, j[i]]
                            )
    for key, table in [("test", rows), ("alarms", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasekite" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
