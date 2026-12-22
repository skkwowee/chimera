"""Labradorite. Refit stale cue channels on identical decision cases.

Each decision includes all eligible helpers. Score outcomes exactly
as defined at the later evaluation clock. Masking the live roster
does not change between wound and decision. Do not require a new gun.
Bootstrap entire series holding the fitted probabilities fixed.
"""

import numpy as np
import pandas as pd
from garnetscore16 import tasks
from labradoritefreeze16 import MAIN, OUT, SPLITS, TEST, load, path
from labradoritescore16 import bootstrap, development, loss, truth


def read(z, s, k):
    with np.load(path(s, k)) as f:
        for col in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[col], f[col])
        p = f["pred"].astype(float)
    return tasks(np.c_[p, np.zeros((len(p), 40))])


def main():
    z = load()
    d = development()[0]
    y = truth(z)
    rows = []
    for age in (16, 32):
        m = z["age"] == age
        stat = bootstrap(d, z["r"][m])
        for s in SPLITS:
            bank = {k: read(z, s, k) for k in MAIN + (TEST if s == "strict" else ())}
            pairs = [(k, "now") for k in bank if k != "now"]
            if s == "strict":
                pairs.extend([("injury", k) for k in ("half", "sense", "hear_first", "see_first")])
            for ref, key in pairs:
                for name in ("reply", "any", "survive", "finish", "trade", "safe", "win"):
                    a = bank[ref][name][m]
                    b = bank[key][name][m]
                    target = y[name][m]
                    l1, l2 = loss(target, a), loss(target, b)
                    rows.append(
                        dict(
                            split=s,
                            age=age,
                            metric=name,
                            ref=ref,
                            model=key,
                            n=m.sum(),
                            obs=target.sum() / m.sum(),
                            refmean=a.sum() / m.sum(),
                            mean=b.sum() / m.sum(),
                            base=l1.mean(),
                            score=l2.mean(),
                            **stat(l1 - l2),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "labradoriteupdate.csv", index=False, float_format="%.10f")
    print(out.query("age==32 and metric=='reply' and model=='now'").to_string(index=False))


if __name__ == "__main__":
    main()
