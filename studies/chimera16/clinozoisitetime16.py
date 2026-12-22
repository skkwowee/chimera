"""Clinozoisite. Score firing clocks by live-player decision.

Primary compares exact vs eight-tick recency for the next half
second's gunfire at injury. All active slots contribute equally.
Resample whole series at fixed predictions. Each age and scope has
different eligibility, determined through the observation tick.
Empty retains counts. Count repeats those counts on occupied ticks,
including a binary presence flag. Recent removes count, span and
first-fire terms from the new block and trains only at +16 and +32.
It changes both features and training rows. It cannot isolate recency.
Offset rolls only within bins.
"""

import numpy as np
import pandas as pd
from andalusiteear16 import path as previous
from andalusitesound16 import BANK
from axinitepair16 import load
from axiniteprice16 import OUT, bootstrap, development
from clinozoisitefire16 import MAIN, SPLITS, TASKS, TEST, groups, path


def check(z, s, k, f):
    if k not in ("exact", "empty") or (k == "exact" and s != "strict"):
        return
    with np.load(previous(s, "own" if k == "exact" else "empty")) as old:
        for name, j in (("shot", 3), ("hit", 6)):
            np.testing.assert_allclose(f[name], old["actor"][:, :, j], atol=1.0e-6)
            np.testing.assert_allclose(
                f["err"][:, 0, list(TASKS).index(name)],
                ((f[name].astype(float) - z["ten_y"][:, :, j]) ** 2 * z["ten_live"]).sum(1),
                atol=1.0e-7,
            )


def main():
    z = load()
    with np.load(BANK) as f:
        for k in ("r", "v", "tick", "age"):
            np.testing.assert_array_equal(z[k], f[k])
        for k in ("own", "near"):
            z["ear_" + k] = np.unpackbits(f[k], axis=-1).astype(bool)
    d = development()[0]
    masks = {}
    for age in (0, 16, 32):
        m = z["age"] == age
        for j, (group, live) in enumerate(groups(z).items()):
            ix = np.where(live & m[:, None])[0]
            active, n = np.unique(ix, return_counts=True)
            masks[age, group] = (active, n, j, bootstrap(d, z["r"][ix]))
    rows = []
    for s in SPLITS:
        for k in MAIN + (TEST if s == "strict" else ()):
            with np.load(path(s, k)) as f:
                for c in ("r", "tick", "age", "v"):
                    np.testing.assert_array_equal(f[c], z[c])
                check(z, s, k, f)
                err = f["err"]
            if k == "exact":
                best = err
                continue
            for (age, scope), (ix, n, j, stat) in masks.items():
                for t, task in enumerate(TASKS):
                    a, b = best[ix, j, t], err[ix, j, t]
                    rows.append(
                        dict(
                            split=s,
                            age=age,
                            scope=scope,
                            ref=k,
                            task=task,
                            n=n.sum(),
                            score=a.sum() / n.sum(),
                            base=b.sum() / n.sum(),
                            **stat(np.repeat((b - a) / n, n)),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "clinozoisitetime.csv", index=False, float_format="%.10f")
    print(out.query("age==0 and scope=='all' and ref=='coarse' and task=='shot'").to_string(index=False))


if __name__ == "__main__":
    main()
