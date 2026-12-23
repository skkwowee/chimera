"""Evaluate screened damage and exact victim probabilities. Distinguish
the observer's own past evidence from hypothetical team information."""

import numpy as np
import pandas as pd
from crocoitebearingpair16 import FILE, development, g, sample
from crocoitebondscore16 import OUT, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        q, w, p, s, y, lag = [f[k] for k in ("q", "w", "p", "s", "y", "lag")]
        u = s[q]
        ids, r = np.unique(z["r"][u], return_inverse=True)
        tick = z["t"][u]
        own, team = f["own_seen"], f["team_seen"]
        choice = own | team
        plan = units(
            dict(r=ids),
            r,
            dict(
                all=q >= 0, seen=choice, own=own, relay=team & ~own, recent=(f["team_lag"] <= 64) & ~own, none=~choice
            ),
        )
        ownplan = units(dict(r=ids), r, dict(own=own, donor=f["own_donor"], old=own & (f["own_lag"] > 64)))
        print(len(q), len(ids), choice.sum(), y[choice].sum(0))
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = {k[len(split) + 1 :]: f[k].astype(float) for k in f.files if k.startswith(split + "_")}
            loss = {k: (a - y) ** 2 for k, a in pred.items()}
            score(
                rows,
                d,
                plan,
                split,
                "memory",
                {k: v[:, [0, 4, 5]] for k, v in loss.items()},
                ["contact", "kill", "death"],
                "full",
            )
            score(
                rows,
                d,
                ownplan,
                split,
                "personal",
                {k: v for k, v in loss.items() if k in ("base", "own", "ownage", "ownwrong", "now", "full")},
                ["contact", "quick", "give", "take", "kill", "death"],
                "own",
            )
            score(
                rows,
                d,
                plan,
                split,
                "current",
                {k: v[:, :2] for k, v in loss.items() if k in ("base", "full", "both", "nav", "now")},
                ["contact", "quick"],
                "now",
            )
            for mode in ("own", "full", "now", "nav"):
                v = pred[mode][:, 0]
                for cut in (0.15, 0.25, 0.35, 0.45, 0.55):
                    j = np.flatnonzero((v >= cut) & (own if mode == "own" else choice))
                    if not len(j):
                        continue
                    j = j[np.lexsort((p[j], w[j], -v[j], tick[j], r[j]))]
                    group = j[np.unique(r[j], return_index=True)[1]]
                    hit = group[lag[group] < 999]
                    miss = group[lag[group] == 999]
                    rows.append(
                        dict(
                            panel="call",
                            scope="own" if mode == "own" else "seen",
                            split=split,
                            design=mode,
                            cut=cut,
                            n=len(group),
                            hits=len(hit),
                            forecast=v[group].mean(),
                            lead=np.median(lag[hit]) if len(hit) else np.nan,
                            early=(lag[hit] >= 32).sum(),
                            only_team=(~own[group]).sum(),
                            possible=len(plan["own" if mode == "own" else "seen"][0]),
                        )
                    )
                    if split == "strict" and cut == 0.35 and mode in ("full", "own", "nav"):
                        for sel in (hit[lag[hit] >= 32], miss):
                            for a in sel[:2]:
                                print(
                                    mode,
                                    d.iloc[ids[r[a]]][["demo", "round"]].tolist(),
                                    tick[a],
                                    w[a],
                                    p[a],
                                    v[a],
                                    f["own_lag"][a],
                                    f["team_lag"][a],
                                    lag[a],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitebearingrecall.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
