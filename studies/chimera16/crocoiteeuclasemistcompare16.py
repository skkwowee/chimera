"""Compare survival to rival-specific forecasts at either horizon and score the shooter."""

import numpy as np
import pandas as pd
from crocoiteeuclasemistchain16 import FILE as CHAIN
from crocoiteeuclasemistduel16 import DATA, FILE, OUT, SPLITS, load
from crocoiteeuclasemistnet16 import FILE as DIRECT
from crocoiteeuclasemistscore16 import canonical, first, losses, score, units
from crocoiteeuclasemisttilt16 import FILE as TILT


def main():
    b, z, d, _ = load()
    rows = []
    calls = []
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    t = z["t"][b["s"]]
    clean = canonical(r, t)
    with (
        np.load(DATA) as a,
        np.load(FILE) as f,
        np.load(DIRECT) as direct,
        np.load(CHAIN) as chain,
        np.load(TILT) as tilt,
    ):
        q, p = a["q"], a["p"]
        groups = units(
            dict(r=ids),
            r[q],
            dict(all=q >= 0, canonical=clean[q], aimed=a["view"][:, 0] >= 0.25, silent=a["terms"][:, 0] > 0),
        )
        for split in SPLITS:
            k = split + "_"
            for key, h in [("early", 64), ("death", 128)]:
                y = b["y"][q, p] & (a["lag"] <= h)[:, None]
                hit = y.any(1)
                target = np.c_[y, ~hit]
                src, suffix = (chain, "_killer") if h == 64 else (f, "")
                values = {"direct": losses(hit.astype(float), direct[k + key + "_full"])}
                if h == 128:
                    values["gale"] = losses(hit.astype(float), tilt[k + "gale_risk"])
                race = {}
                for name in ("base", "cue", "full") if h == 64 else ("base", "cue", "full", "wrong", "prior"):
                    x = src[k + name + suffix]
                    v = x.sum(1)
                    values[name] = losses(hit.astype(float), v)
                    complete = np.c_[x, 1 - v]
                    race[name] = np.c_[
                        ((target - complete) ** 2).sum(1), -np.log((target * complete).sum(1).clip(1e-12))
                    ]
                    if name != "full":
                        continue
                    who = x.argmax(1)
                    correct = y[np.arange(len(q)), who]
                    for cut in (0.15, 0.3, 0.45, 0.6):
                        ix = first(r[q], t[q], v >= cut, v)
                        u = ix[hit[ix]]
                        if not len(ix):
                            continue
                        lag = a["lag"]
                        calls.append(
                            dict(
                                split=split,
                                target=key,
                                cut=cut,
                                total=len(ids),
                                flags=len(ix),
                                forecast=v[ix].mean(),
                                hits=len(u),
                                false=len(ix) - len(u),
                                right=correct[ix].sum(),
                                lead_ms=np.median(lag[u]) * 1000 / 64 if len(u) else np.nan,
                                over_half=(lag[u] > 32).sum(),
                                reply=a["reply"][u].sum(),
                            )
                        )
                        if split == "strict" and cut == 0.45:
                            for pool in (u, ix[~hit[ix]]):
                                for j in pool[:2]:
                                    print(
                                        key,
                                        ids[r[q[j]]],
                                        t[q[j]],
                                        p[j],
                                        v[j],
                                        lag[j],
                                        who[j] + 5 * (1 - p[j] // 5),
                                        correct[j],
                                    )
                score(rows, d, groups, split, key, values, ["brier", "log"], "full")
                score(rows, d, groups, split, key, race, ["joint", "joint_log"], "full")
            print(split)
    for name, table in dict(compare=rows, flags=calls).items():
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasemist" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
