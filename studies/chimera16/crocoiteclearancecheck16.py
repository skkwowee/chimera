"""One-vote per round scoring. Separate true opportunity forecasting
from diagnostics on live pairs. Future availability never selects a call."""

import numpy as np
import pandas as pd
from crocoiteclearanceopen16 import FILE, NAMES, development, g, sample
from crocoitecontestscore16 import OUT, score, units


def first(z, s, h, v, p, mask, cut):
    rr = z["r"][s]
    time = z["t"][s] + h
    take = np.flatnonzero(mask & (p >= cut))
    order = take[np.lexsort((v[take], s[take], -p[take], time[take], rr[take]))]
    return order[np.unique(rr[order], return_index=True)[1]]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, h, v, i, y, ok, choice, eye, body, ground = [
            f[k] for k in ("s", "h", "p", "v", "y", "ok", "choice", "eye", "body", "ground")
        ]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        pt = eye[:, :2].any(1)
        hull = body[:, :2].any(1)
        safe = ground[:, :2].any(1)
        active = ground[:, 2]
        backwards = ground[:, 3]
        fast = active & ~backwards
        away = backwards & ~active
        named = dict(
            all=h >= 0, choice=choice, point=pt, ground=safe, excluded=pt & ~safe, blocked=~pt, live=ok, onset=h == 0
        )
        plan = units(dict(r=ids), r, named)
        for scope, mask in {
            **named,
            "lost_wall": pt & ~hull,
            "lost_floor": hull & ~safe,
            "forward": fast,
            "reverse": away,
            "both": active & backwards,
        }.items():
            b = np.flatnonzero(mask)
            rows.append(
                dict(
                    panel="observed",
                    scope=scope,
                    n=len(b),
                    rounds=len(np.unique(r[b])),
                    available=ok[b].sum(),
                    **dict(zip(NAMES, y[b].sum(0), strict=True)),
                )
            )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            direct = bank.pop("direct", None)
            loss = {k: (p - y) ** 2 for k, p in bank.items()}
            score(rows, d, plan, split, "events", loss, NAMES, "full")
            if direct is not None:
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "direct",
                    dict(full=loss["full"][:, 1:2], direct=(direct - y[:, 1:2]) ** 2),
                    ["open32"],
                    "full",
                )
            for mode in ("full", "none", "wrong", "simple"):
                p = bank[mode][:, 1]
                for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
                    j = first(z, s, h, v, p, h >= 0, cut)
                    if not len(j):
                        continue
                    rows.append(
                        dict(
                            panel="first",
                            scope="all",
                            split=split,
                            design=mode,
                            n=len(j),
                            possible=len(ids),
                            cut=cut,
                            forecast=p[j].mean(),
                            hits=y[j, 1].sum(),
                            available=ok[j].sum(),
                            grounded=safe[j].sum(),
                            **dict(zip(NAMES, y[j].sum(0), strict=True)),
                        )
                    )
                    if mode == "full" and split == "strict" and cut == 0.3:
                        for ix in (j[(y[j, 1] > 0) & (y[j, 3] > 0) & (y[j, 4] == 0)], j[(y[j, 1] == 0) & ok[j]]):
                            for t in ix[:2]:
                                print(
                                    d.iloc[z["r"][s[t]]][["demo", "round"]].tolist(),
                                    z["t"][s[t]] + h[t],
                                    v[t],
                                    i[t],
                                    p[t],
                                    y[t],
                                    eye[t],
                                    ground[t],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteclearancecheck.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
