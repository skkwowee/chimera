"""Test width versus teammate availability. Death labels cap at the preplant deadline."""

import numpy as np
import pandas as pd
from crocoitefrontcross16 import FILE, NAMES, development, g, sample
from crocoitefrontfirst16 import OUT, earliest, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, w, p, h, link, angle, y, aim, end = [
            f[k] for k in ("s", "w", "p", "h", "link", "angle", "y", "aligned", "end")
        ]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        clear = link[:, 0] > 0
        ready = link[:, 1] > 0
        wide = angle[:, 1] >= 45
        both = ready & aim
        first = earliest(z, s, h, w, p, s >= 0)
        groups = dict(
            all=s >= 0,
            first=first,
            clear=clear,
            ready=ready,
            both=both,
            wide=wide & aim,
            narrow=both & ~wide,
            solo=aim & ~clear,
        )
        plan = units(dict(r=ids), r, groups)
        for scope, mask in groups.items():
            j = np.flatnonzero(mask)
            rows.append(
                dict(
                    panel="observed",
                    scope=scope,
                    n=len(j),
                    rounds=len(np.unique(r[j])),
                    duration=np.median(end[j] - h[j]),
                    **dict(zip(NAMES, y[j, : len(NAMES)].sum(0), strict=True)),
                )
            )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            losses = {k: (a[:, : len(NAMES)] - y[:, : len(NAMES)]) ** 2 for k, a in bank.items()}
            score(rows, d, plan, split, "events", losses, NAMES, "full")
            score(rows, d, plan, split, "count", losses, NAMES, "count")
    pd.DataFrame(rows).to_csv(OUT / "crocoitefrontcheck.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
