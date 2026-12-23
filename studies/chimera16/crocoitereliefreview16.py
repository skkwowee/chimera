"""Review first strictly prospective trade call per round. Separate
the holder's status, line, later survival and round result. One call
per round before any stratification, even if multiple fights occur."""

import numpy as np
import pandas as pd
from crocoiteonairpair16 import OUT, score, units
from crocoitereliefearly16 import FILE, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        r, h, v, i, u, down, y, prior, kill = [f[k] for k in ("r", "h", "v", "i", "u", "down", "y", "prior", "kill")]
        ids, rid = np.unique(z["r"][r], return_inverse=True)
        time = z["t"][r] + h
        seen = z["view"][r, np.searchsorted(z["hs"], h), v, i]
        win = d.win.to_numpy()[z["r"][r]] == (v < 5)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = f[split + "_full"][:, 2]
            sel = np.flatnonzero((~prior) & (p >= 0.3))
            order = sel[np.lexsort((v[sel], r[sel], -p[sel], time[sel], rid[sel]))]
            j = order[np.unique(rid[order], return_index=True)[1]]
            masks = dict(all=h >= 0, down=down, other=~down, line=seen, screen=~seen, early=h <= 16, late=h > 16)
            plan = units(dict(r=ids), rid[j], {k: a[j] for k, a in masks.items()})
            score(
                rows,
                d,
                plan,
                split,
                "calibration",
                dict(observed=y[j, 2:3], forecast=p[j, None]),
                ["trade"],
                "forecast",
            )
            for scope, mask in masks.items():
                a = j[mask[j]]
                hit = a[y[a, 2] > 0]
                miss = a[y[a, 2] == 0]
                for name, b in dict(trade=hit, miss=miss).items():
                    rows.append(
                        dict(
                            panel="result",
                            split=split,
                            scope=scope,
                            design=name,
                            n=len(b),
                            wins=win[b].sum(),
                            dead=y[b, 3].sum(),
                            hits=y[b, 0].sum(),
                            lead=np.median(kill[b]) if len(b) and name == "trade" else np.nan,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitereliefreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
