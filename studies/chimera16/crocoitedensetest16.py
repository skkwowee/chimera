"""Score at the new decision point only. Earlier predictions on this
subset are stale diagnostics, never a rule to select original alerts."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import OUT, score, units
from crocoitedensenet16 import FILE as NET
from crocoitedenseupdate16 import FILE, NAMES, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(NET) as b:
        ix, s, w, p, v, y, h, give, take = [f[k] for k in ("ix", "s", "w", "p", "v", "y", "h", "give", "take")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        named = dict(all=s >= 0, original=w == v, relief=(w != v) & b["vacant"][ix], early=h <= 64, late=h > 64)
        plan = units(dict(r=ids), r, named)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            direct = bank.pop("direct", None)
            loss = {k: (a - y) ** 2 for k, a in bank.items()}
            score(rows, d, plan, split, "events", loss, NAMES, "full")
            compare = dict(full=loss["full"][:, :1], stale=(b[split + "_full"][ix, 4:5] - y[:, :1]) ** 2)
            if direct is not None:
                compare.update(direct=(direct - y[:, :1]) ** 2)
            score(rows, d, plan, split, "decision", compare, ["first"], "full")
            for mode in ("full", "current", "bare"):
                for scope in ("all", "relief", "original"):
                    for k in (0, 2, 3):
                        pred = bank[mode][:, k]
                        for cut in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                            j = first(z, s, h, w, pred, named[scope], cut)
                            if not len(j):
                                continue
                            hit = j[y[j, k] > 0]
                            rows.append(
                                dict(
                                    panel="alert",
                                    endpoint=NAMES[k],
                                    scope=scope,
                                    split=split,
                                    design=mode,
                                    cut=cut,
                                    n=len(j),
                                    possible=len(plan[scope][0]),
                                    forecast=pred[j].mean(),
                                    hits=len(hit),
                                    lead=np.median(give[hit] - h[hit]) if len(hit) else np.nan,
                                    **dict(zip(NAMES, y[j].sum(0), strict=True)),
                                )
                            )
                            if split == "strict" and mode == "full" and scope == "relief" and k == 0 and cut == 0.6:
                                for group in (hit, j[take[j] < give[j]], j[take[j] == give[j]]):
                                    for i in group[:2]:
                                        print(
                                            d.iloc[z["r"][s[i]]][["demo", "round"]].tolist(),
                                            z["t"][s[i]] + h[i],
                                            w[i],
                                            v[i],
                                            p[i],
                                            pred[i],
                                            h[i],
                                            give[i],
                                            take[i],
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoitedensetest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
