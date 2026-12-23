"""Lead-aware forecasts. Compare the same outcome on the same rows.
On delayed delivery, include only duels unresolved after 16 ticks.
Condition the forecast on that survival without updating any poses.
"""

import numpy as np
import pandas as pd
from crocoiterolealert16 import DUEL, at, e, g, load, m, pair, plans, slot, timing
from crocoiteroleclock16 import FILE, labels


def main():
    d, z, code = load()
    source, victim = timing(z)
    state = labels(z)
    live = z["dmg"] < at(z, -1)[np.arange(len(code)), z["j"], 5]
    ok = (source > 128) & (victim <= 128)
    open16 = (source > 16) & (victim > 16)
    useful = ok & open16
    np.testing.assert_array_equal(useful, (state == 8) | (state == 11))
    rows = []
    with np.load(FILE) as f, np.load(DUEL) as b:
        for bank in (f, b):
            for key in ("r", "t", "i", "j"):
                np.testing.assert_array_equal(z[key], bank[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            base = pair(z, b[split + "_pair"], code)[0][:, 2]
            # Scale the ordinary pair forecast by the training fraction
            # of timely resolutions among correct endpoints.
            scaled = np.zeros(len(base))
            for tr, te in zip(*cv, strict=True):
                scaled[te] = base[te] * open16[tr & live & ok].mean()
            for mode, mask, y, cuts in (
                ("timely", live, useful, (0.25, 0.35, 0.45)),
                ("delayed", live & open16, ok, (0.5, 0.6, 0.7)),
                ("ordinary", live, ok, (0.5, 0.6, 0.7)),
            ):
                ps = {"scaled": scaled, "direct": f[split + "_direct"][:, 1]} if mode == "timely" else {"pair": base}
                for name in ("track", "full", "still", "mute", "blind"):
                    key = split + "_" + name
                    if key not in f:
                        continue
                    p = f[key]
                    mass = p[:, 8] + p[:, 11]
                    if mode == "delayed":
                        mass = mass / (p[:, 0] + p[:, 7:].sum(1))
                    if mode == "ordinary":
                        mass = mass + p[:, 2] + p[:, 5]
                    ps[name] = mass
                for scope, (r, reduce) in plans(z, mask).items():
                    a = {k: reduce(((v - y) ** 2)[:, None]) for k, v in ps.items()}
                    for k, v in a.items():
                        if k != "track":
                            g.summarize(
                                rows,
                                d.iloc[r].reset_index(drop=True),
                                mode,
                                split,
                                scope,
                                k + "_vs_track",
                                ["brier"],
                                v,
                                a["track"],
                            )
                    if scope == "round":
                        print(split, mode, {k: round(float(v.mean()), 6) for k, v in a.items()})
                for name, p in ps.items():
                    for cut in cuts:
                        sel = e.first_crossing(z, np.where(mask, p, -1), cut)
                        if not len(sel):
                            continue
                        good = sel[y[sel]]
                        wait = 16 if mode == "delayed" else 0
                        rows.append(
                            dict(
                                panel="alert",
                                split=split,
                                scope=mode,
                                design=name,
                                cut=cut,
                                n=len(sel),
                                eligible=len(np.unique(z["r"][mask])),
                                hits=len(good),
                                forecast=p[sel].mean(),
                                observed=y[sel].mean(),
                                lead=np.median(victim[good] - wait) / 64 if len(good) else np.nan,
                            )
                        )
                        if split == "strict" and mode == "timely" and name == "track" and cut == 0.35:
                            for ids in (good, sel[~y[sel]]):
                                if not len(ids):
                                    continue
                                j = ids[np.argmax(p[ids])]
                                h = d.iloc[z["r"][j]]
                                print(
                                    h.demo,
                                    h["round"],
                                    z["t"][j],
                                    slot(z["i"][j]),
                                    slot(z["j"][j]),
                                    p[j],
                                    source[j],
                                    victim[j],
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteroletime.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
