"""Within-snapshot contrasts of who starts moving to their own farther site.

Among previously slow CTs, compare a listener within the latest reported
enemy step radius to slow peers outside. Use one contrast per mixed
snapshot. Require the same destination in a separate check. A further
restriction removes estimated direct opponent sight from both groups.
Raw and residual differences describe association only.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gapvoice16 import steps
from history16 import OUT, development


def main():
    d, h, *_ = development()
    rows = []
    msg = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1]
    sight = np.load(OUT / "pastview-local.npz")["possible"][:, -2:, 5:, :5].any((1, 3))
    age = steps(h, np.arange(len(d)), msg)[:, :, :5, 5:]
    recent = ((age > 0) & (age < 64)).any((1, 2))
    for split in ("maps", "teams", "extra"):
        with np.load(OUT / f"rotatesense-{split}-local.npz") as z:
            r, j, t, y, p, q = z["r"], z["j"], z["target"], z["y"], z["motion"], z["actual"]
        seen = sight[r, j - 5]
        local = recent[r, j - 5]
        for scope, valid, same in [("all", r >= 0, False), ("same", r >= 0, True), ("hidden", ~seen, True)]:
            g = r * 2 + t * int(same)
            masks = [valid & v for v in (local, ~local)]
            n = [np.bincount(g, m) for m in masks]
            ix = np.flatnonzero(np.minimum(*n) > 0)
            if not len(ix):
                continue
            diff = setup(d, ix // 2)
            for key, values in dict(observed=y, motion=p, assigned=q, excess=y - p).items():
                a, b = [np.bincount(g, m * values)[ix] / count[ix] for m, count in zip(masks, n, strict=True)]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        measure=key,
                        pairs=len(ix),
                        inside=a.mean(),
                        outside=b.mean(),
                        **diff(a - b),
                    )
                )
        print(split, local.sum(), y[local].sum(), (~local).sum(), y[~local].sum(), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "rotatehear.csv", index=False)
    print(out.query("measure=='observed'").to_string(index=False))


if __name__ == "__main__":
    main()
