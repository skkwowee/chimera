"""Common event/team/map exclusions for the two-site C4 race.

Use fixed development features and the mixed-pool direct protocol of
pressmatch16. All training cases belong to other events, teams and maps.
The old mixed-pool baseline must reproduce on the same 24968 windows.
Series and rounds have equal weight within each reporting slice.
"""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from leanclock16 import fit, weights
from leanforce16 import models
from pressmatch16 import compare
from scipy.special import expit


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    pre, state, book, z = models(d, h)
    r = np.flatnonzero(pre)
    y = d.win.to_numpy()[r]
    names = [
        "contrast",
        "continuous",
        "mixed",
        "race",
        "choice",
        "neutral",
        "opposite",
        "arrival",
        "count",
        "discount",
        "skilled",
        "no_clock",
        "no_race",
        "go",
    ]
    parts = ((np.flatnonzero(a), np.flatnonzero(b)) for a, b in partners(d, r, n, "both", True))
    raw, used = fit(state[r], {k: book[k][r] for k in names}, y, parts)
    assert used.all()
    p = {k: expit(v) for k, v in raw.items()}
    with np.load(OUT / "pressmatch-local.npz") as old:
        np.testing.assert_array_equal(old["r"], r)
        np.testing.assert_allclose(old["contrast"], p["contrast"], atol=1e-9, rtol=0)
        p["base"] = old["base"]
    np.savez(OUT / "leanfield-local.npz", r=r, **p)
    rows = []
    small = z["small"][r]
    drop = z["known"][r] & ~z["held"][r]
    masks = dict(
        all=pre[r],
        core=r < n,
        extra=r >= n,
        small=small,
        large=~small,
        held=z["held"][r],
        dropped=drop,
        early=z["left"][r] > 45,
        late=z["left"][r] <= 45,
    )
    for scope, m in masks.items():
        frame = d.iloc[r[m]]
        w = weights(frame)
        pairs = [
            ("choice", k)
            for k in ["continuous", "base", "contrast", "mixed", "race", "neutral", "opposite", "no_clock", "no_race"]
        ]
        pairs += [(k, "choice") for k in ("arrival", "count", "discount", "skilled", "go")]
        pairs += [("mixed", "continuous"), ("continuous", "contrast")]
        for model, ctrl in pairs:
            row = compare(frame, y[m], p[ctrl][m], p[model][m], w)
            rows.append(dict(scope=scope, model=model, ref=ctrl, **row))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "leanfield.csv", index=False)
    print(df.query("model=='choice' and ref=='continuous'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
