"""Score only at the later clock when a ray has already appeared.
Signed all-cause death and gun-trade labels use only the remaining window."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import OUT, score, units
from crocoitetakeafter16 import FILE, NAMES, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, p, w, v, h, y, origin, aligned, ready = [
            f[k] for k in ("s", "p", "w", "v", "h", "y", "origin", "aligned", "ready")
        ]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        hand = origin[:, 4] > 0
        own = origin[:, 0] > 0
        opponent = origin[:, 1] > 0
        named = dict(all=s >= 0, returner=w == v, teammate=w != v, handoff=hand, own=own, enemy=opponent)
        plan = units(dict(r=ids), r, named)
        for name, mask in named.items():
            for cut in (5, 15):
                a, b = ((aligned <= cut) & ready).T
                for design, gate in dict(all=s >= 0, one=a & ~b, two=b & ~a, both=a & b, neither=~a & ~b).items():
                    j = np.flatnonzero(mask & gate)
                    rows.append(
                        dict(
                            panel="observed",
                            scope=name,
                            design=design,
                            cut=cut,
                            n=len(j),
                            rounds=len(np.unique(r[j])),
                            **dict(zip(NAMES, y[j].sum(0), strict=True)),
                        )
                    )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            loss = {k: (pred - y) ** 2 for k, pred in bank.items()}
            score(rows, d, plan, split, "events", loss, NAMES, "full")
            for mode in ("full", "blind", "plain"):
                for k in (0, 1, 4, 6):
                    pred = bank[mode][:, k]
                    for scope in ("all", "handoff"):
                        for cut in (0.4, 0.5, 0.6, 0.7, 0.8):
                            j = first(z, s, h, w, pred, named[scope], cut)
                            if not len(j):
                                continue
                            rows.append(
                                dict(
                                    panel="alerts",
                                    scope=scope,
                                    split=split,
                                    design=mode,
                                    endpoint=NAMES[k],
                                    n=len(j),
                                    possible=len(plan[scope][0]),
                                    cut=cut,
                                    forecast=pred[j].mean(),
                                    hits=y[j, k].sum(),
                                    **dict(zip(NAMES, y[j].sum(0), strict=True)),
                                )
                            )
                            if split == "strict" and scope == "handoff" and mode == "full" and k == 4 and cut == 0.6:
                                for ix in (j[y[j, k] > 0], j[y[j, k] == 0]):
                                    for i in ix[:2]:
                                        print(
                                            d.iloc[z["r"][s[i]]][["demo", "round"]].tolist(),
                                            z["t"][s[i]] + h[i],
                                            w[i],
                                            v[i],
                                            p[i],
                                            pred[i],
                                            aligned[i],
                                            y[i].astype(int),
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoitetakeexchange.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
