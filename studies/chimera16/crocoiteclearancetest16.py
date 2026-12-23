"""Development comparisons for two moving players at fixed horizons.
Evaluate binary calibration and identify the right teammate among responders."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import OUT, first, score, units
from crocoiteclearancelead16 import CAST, FILE, development, g, sample
from crocoiteclearanceopen16 import FILE as PRIOR
from crocoiteclearanceopen16 import NAMES


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(PRIOR) as old, np.load(CAST) as sim:
        for k in ("r", "p", "s", "h", "v", "y"):
            np.testing.assert_array_equal(f[k], old[k])
        r, s, h, v, y, choice = [f[k] for k in ("r", "s", "h", "p", "y", "choice")]
        ids, rid = np.unique(z["r"][s], return_inverse=True)
        plan = units(dict(r=ids), rid, dict(all=h >= 0, choice=choice, onset=h == 0))
        seen = sim["seen"]
        for dt, k in ((16, 1), (32, 3)):
            for mode, b in enumerate(("forward", "reverse")):
                for j, name in enumerate(("observer", "target", "joint")):
                    use = seen[:, mode, k, j]
                    rows.append(
                        dict(
                            panel="cast",
                            scope=name,
                            design=b,
                            dt=dt,
                            n=use.sum(),
                            opened=y[use, int(dt == 32)].sum(),
                            hit=y[use, 6].sum(),
                            trade=y[use, 7].sum(),
                        )
                    )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k.removeprefix(split + "_"): f[k].astype(float) for k in f.files if k.startswith(split + "_")}
            direct = bank.pop("direct", None)
            bank["plain"] = old[split + "_full"]
            loss = {k: (p - y) ** 2 for k, p in bank.items()}
            score(rows, d, plan, split, "events", loss, NAMES, "forward")
            if direct is not None:
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "direct",
                    dict(forward=loss["forward"][:, 1:2], direct=(direct - y[:, 1:2]) ** 2),
                    ["open32"],
                    "forward",
                )
            for name, p in bank.items():
                for j in (0, 1, 6, 7):
                    q = p[:, j]
                    for cut in (0.1, 0.2) if j == 7 else (0.2, 0.3, 0.4):
                        b = first(z, s, h, v, q, h >= 0, cut)
                        if not len(b):
                            continue
                        rows.append(
                            dict(
                                panel="call",
                                scope=NAMES[j],
                                design=name,
                                split=split,
                                cut=cut,
                                n=len(b),
                                expected=q[b].mean(),
                                hits=y[b, j].sum(),
                                open16=y[b, 0].sum(),
                                open32=y[b, 1].sum(),
                                hit=y[b, 6].sum(),
                                trade=y[b, 7].sum(),
                                dead=y[b, 8].sum(),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteclearancetest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
