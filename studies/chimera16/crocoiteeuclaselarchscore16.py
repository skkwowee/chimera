"""Paired forecast checks, including visible threats, both sides and first-round flags."""

import numpy as np
import pandas as pd
from crocoiteeuclasejadeeval16 import losses, score
from crocoiteeuclaselarchnet16 import DATA, FILE, OUT, SPLITS, labels, load
from crocoitefeedscore16 import first, units


def main():
    b, z, d, active = load()
    rows = []
    calls = []
    with np.load(DATA) as a, np.load(FILE) as f:
        q, p = a["q"], a["p"]
        ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
        t = z["t"][b["s"]][q]
        exposed = a["base"][:, 13] >= 0.25
        eligible = a["swap"] & a["peers"].any(1)
        groups = units(
            dict(r=ids), r[q], dict(all=p >= 0, aimed=exposed, other=~exposed, choice=eligible, T=p < 5, CT=p >= 5)
        )
        for split in SPLITS:
            for key, y in labels(a).items():
                prefix = split + "_" + key + "_"
                pred = {j[len(prefix) :]: f[j] for j in f if j.startswith(prefix)}
                costs = {name: losses(y.astype(float), v) for name, v in pred.items()}
                for ref in ("full", "move", "cue"):
                    sub = groups if ref == "full" else {"all": groups["all"]}
                    score(rows, d, sub, split, key, costs, ["brier", "log"], ref)
                for name in ("full", "move", "cue"):
                    v = pred[name]
                    lag = a[dict(cover="support", hurt="incoming", death="down")[key]]
                    for cut in (0.25, 0.45, 0.65, 0.8):
                        u = first(r[q], t, v >= cut, v)
                        if not len(u):
                            continue
                        h = u[y[u]]
                        miss = u[~y[u]]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                target=key,
                                cut=cut,
                                total=len(ids),
                                eligible=len(np.unique(r[q])),
                                n=len(u),
                                forecast=v[u].mean(),
                                hits=len(h),
                                false=len(miss),
                                lead_ms=np.median(lag[h]) * 1000 / 64 if len(h) else np.nan,
                                focal_hurt=(a["incoming"][h] <= 128).sum(),
                                focal_dead=(a["down"][h] <= 128).sum(),
                            )
                        )
                        if name == "full" and split == "strict" and cut == 0.65:
                            for i in [*h[:1], *miss[:1]]:
                                print(
                                    key,
                                    ids[r[q[i]]],
                                    t[i],
                                    p[i],
                                    a["rival"][i],
                                    v[i],
                                    a["support"][i],
                                    a["incoming"][i],
                                    a["down"][i],
                                )
    for key, table in [("score", rows), ("calls", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclaselarch" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
