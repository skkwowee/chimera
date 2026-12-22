"""Mimetite. Cross casualty supervision with compact route prices.
Follow-up to the bridge sweep. Reuse the same conditional prices
under both predicted distributions. First crossing for changes to
actor win probability relative to the no-casualty scenario. This
is a model comparison and should not be read as an intervention.
"""

import numpy as np
import pandas as pd
from johannseniteaudit16 import slot
from mimetitebridge16 import development, forms, g, law, load, m, masks, read, roster
from mimetiteprice16 import direct
from mimetiteweight16 import FILE
from seranditescore16 import e


def estimate(z, cv, core, delta):
    y = z["win"].astype(float)
    out = np.zeros((len(y), 11))
    for tr, te in zip(*cv, strict=True):
        base, st = m.transform(core, tr)
        coef = m.logistic(np.c_[base, 4 * delta[tr]], y[tr], penalty=120)
        out[te] = m.expit((st(core[te]) @ coef[:-1])[:, None] + 4 * np.arange(-5, 6) * coef[-1])
    return out


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    arms = forms(z, w, core)
    compact = np.c_[core, arms["full"][0]]
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    code = np.eye(11)[j - i + 5]
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        old = estimate(z, cv, core, b - a)
        route = estimate(z, cv, compact, b - a)
        mass = law(bank[split + "_none"], z) @ code
        before = law(bank[split + "_base"], z) @ code
        pred = dict(
            direct=direct(z, cv, compact),
            baseline=(old * before).sum(1),
            current=(old * mass).sum(1),
            context=(route * before).sum(1),
            joint=(route * mass).sum(1),
        )
        pred["blend"] = (pred["current"] + pred["joint"]) / 2
        loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
        for scope, ix in masks(z, w, us, them).items():
            for x, y in [
                ("baseline", "context"),
                ("baseline", "joint"),
                ("baseline", "blend"),
                ("direct", "joint"),
                ("context", "joint"),
                ("current", "joint"),
                ("joint", "blend"),
            ]:
                g.summarize(
                    rows, meta.iloc[ix], "brier", split, scope, x + "_vs_" + y, ["win"], loss[x][ix], loss[y][ix]
                )
        for cut in (0.05, 0.10, 0.15, 0.2):
            shift = pred["joint"] - route[:, 5]
            for sign in (1, -1):
                idx = e.first_crossing(z, sign * shift, cut)
                if not len(idx):
                    continue
                good = idx[sign * (b[idx] - a[idx]) > 0]
                positive = z["win"][idx] if sign == 1 else 1 - z["win"][idx]
                p = pred["joint"][idx] if sign == 1 else 1 - pred["joint"][idx]
                lead = np.min(np.where(z["live"][good], z["die"][good], 999), axis=1) / 64
                rows.append(
                    dict(
                        panel="calls",
                        split=split,
                        design="gain" if sign == 1 else "loss",
                        cut=cut,
                        n=len(idx),
                        hits=len(good),
                        pwin=p.mean(),
                        won=positive.mean(),
                        margin_p=mass[idx][:, sign * np.arange(-5, 6) > 0].sum(1).mean(),
                        median_s=np.median(lead) if len(good) else np.nan,
                    )
                )
                if split == "strict" and cut == 0.15:
                    for ix in list(good[:1]) + list(idx[sign * (b[idx] - a[idx]) <= 0][:1]):
                        rec = meta.iloc[ix]
                        print(
                            sign,
                            rec["pair"],
                            rec["map"],
                            rec["round"],
                            z["t"][ix],
                            slot(z["u"][ix]),
                            route[ix, 5],
                            pred["joint"][ix],
                            a[ix],
                            b[ix],
                            z["win"][ix],
                            flush=True,
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "mimetitefinal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
