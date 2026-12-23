"""Development-only objective forecasts with a pre-selection sensitivity check."""

import numpy as np
import pandas as pd
from crocoitemapsitenet16 import FILE, cohort, development, g, inventory, sample
from crocoitepulsescore16 import e, m, plans
from crocoitepulsevalue16 import updated


def setup(z):
    u = cohort(z)
    b = {k: z[k][u] for k in ("r", "t", "i", "j")}
    free = ~(inventory(z)[:, :, 12] == 3).any(1)
    units = plans(b, free | ~free)
    units["unselected"] = plans(b, free)["round"]
    units["first_free"] = plans(b, free)["first"]
    lag = z["plant"][u] - b["t"] - 16
    return b, units, free, lag


def main():
    z = sample()
    d = development()[0]
    b, units, free, lag = setup(z)
    plant = (lag <= 768).astype(float)
    x = updated(d, z)[cohort(z)]
    rows = []
    with np.load(FILE) as f:
        for key in b:
            np.testing.assert_array_equal(b[key], f[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            p = np.zeros_like(plant)
            for tr, te in zip(*cv, strict=True):
                a, st = m.transform(x, tr)
                p[te] = m.expit(st(x[te]) @ m.logistic(a, plant[tr], penalty=120))
            ps = {"base": p}
            for key in f.files:
                if key.startswith(split + "_") and f[key].shape[1] > 1:
                    ps[key.removeprefix(split + "_")] = f[key][:, 1]
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                loss = {k: reduce(((val - plant) ** 2)[:, None]) for k, val in ps.items()}
                for k, v in loss.items():
                    if k != "full":
                        g.summarize(rows, meta, "objective", split, scope, k + "_vs_full", ["plant"], v, loss["full"])
            for k, val in ps.items():
                for cut in (0.4, 0.5, 0.6, 0.7, 0.8):
                    sel = e.first_crossing(b, np.where(free, val, -1), cut)
                    if not len(sel):
                        continue
                    good = sel[plant[sel] > 0]
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope="unselected",
                            design=k,
                            cut=cut,
                            n=len(sel),
                            eligible=len(units["unselected"][0]),
                            hits=len(good),
                            forecast=val[sel].mean(),
                            observed=plant[sel].mean(),
                            lead=np.median(lag[good]) / 64 if len(good) else np.nan,
                        )
                    )
                    if split == "strict" and k == "full" and cut == 0.7:
                        for q in sel[:8]:
                            print(d.iloc[b["r"][q]].demo, b["r"][q], b["t"][q], val[q], lag[q] / 64)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitemapscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
