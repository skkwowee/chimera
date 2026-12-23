"""Actor-by-time accuracy, early retrieval calibration and round-first calls."""

import numpy as np
import pandas as pd
from crocoiteeuclaseirisreach16 import CLOCK, ENDS, FILE, OUT, SPLITS, data
from crocoiteeuclasejadeeval16 import score
from crocoitefeedscore16 import first, units


def cost(label, p):
    assert (p.sum((1, 2)) <= 1 + 1e-8).all()
    cum = p.cumsum(2)
    true = label.cumsum(2)
    loss = ((cum - true) ** 2).sum(1)
    time = (cum.sum(1) - true.sum(1)) ** 2
    pi = np.where(label.any((1, 2)), (label * p).sum((1, 2)), 1 - p.sum((1, 2)))
    return np.c_[loss, loss[:, :3].mean(1), time[:, :3].mean(1), -np.log(pi.clip(1e-12))]


def main():
    b, z, d, active, path = data()
    rows = []
    calls = []
    with np.load(FILE) as a, np.load(CLOCK) as f:
        ix = f["ix"]
        s = path["s"][ix]
        t = z["t"][s]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        lag = path["lag"][ix]
        label = f["y"]
        fresh = path["age"][ix] == 0
        plan = units(dict(r=ids), r, dict(all=r >= 0, fresh=fresh, prior=~fresh))
        for split in SPLITS:
            k = split + "_"
            pred = {key[len(k) :]: a[key] for key in a if key.startswith(k)}
            pred.update({key: f[k + key] for key in ("move", "free", "constant")})
            base = pred["constant"].sum(2, keepdims=True)
            for key in ("both", "race", "free", "move"):
                x = pred[key]
                pred["fixed_" + key] = base * x / x.sum(2, keepdims=True).clip(1e-12)
            val = {key: cost(label, p) for key, p in pred.items()}
            metrics = ["1s", "2s", "3s", "5s", "early", "any", "log"]
            for ref in ("free", "both"):
                score(rows, d, {"all": plan["all"]}, split, "timing", val, metrics, ref)
            score(
                rows,
                d,
                plan,
                split,
                "conditional",
                {k: v for k, v in val.items() if k.startswith("fixed_")},
                metrics,
                "fixed_free",
            )
            for key in ("free", "both", "race", "fixed_both"):
                for col, deadline in enumerate(ENDS):
                    prob = pred[key][:, :, : col + 1].sum(2)
                    who = prob.argmax(1)
                    p = prob.max(1)
                    correct = who == path["slot"][ix]
                    for cut in (0.3, 0.5, 0.65):
                        u = first(r, t, p >= cut, p)
                        if not len(u):
                            continue
                        hit = u[correct[u] & (lag[u] <= deadline)]
                        wrong = u[~correct[u] & (lag[u] <= deadline)]
                        late = u[(lag[u] > deadline) & (lag[u] <= 320)]
                        quiet = u[lag[u] > 320]
                        assert len(u) == sum(map(len, [hit, wrong, late, quiet]))
                        calls.append(
                            dict(
                                split=split,
                                model=key,
                                deadline=deadline,
                                cut=cut,
                                calls=len(u),
                                mean=p[u].mean(),
                                hits=len(hit),
                                wrong=len(wrong),
                                late=len(late),
                                quiet=len(quiet),
                                lead_ms=np.median(lag[hit]) * 1000 / 64 if len(hit) else np.nan,
                            )
                        )
                        if key == "both" and split == "strict" and deadline == 128 and cut == 0.5:
                            for h in [*hit[:1], *wrong[:1], *late[:1], *quiet[:1]]:
                                print(ids[r[h]], t[h], who[h], p[h], lag[h], path["slot"][ix[h]])
    for key, table in [("deadline", rows), ("alarms", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclaseiris" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
