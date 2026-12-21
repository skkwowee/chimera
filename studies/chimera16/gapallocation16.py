"""Is likely *pairing* informative, beyond which players may fight?

Use every living cross-team pair on every development snapshot. Normalize
out-of-fold three-second firearm exchange probabilities to unit mass at
each clock. Break pairing by multiplying their two player marginals. This
preserves all ten players' weight individually, including zeros. A second
control gives every live opponent pair equal weight.

Average conditional T-first damage estimates with these weights. A fixed
0.16 times the resulting signed score adjusts T win log odds, at most four
percentage points. This is a sensitivity test, not a calibrated event
probability. Very quiet snapshots get a full vote too. The models for
hypothetical low-risk matchups extrapolate from observed training hits.
"""

import numpy as np
import pandas as pd
from gapconvalue16 import index
from gaplift16 import references
from history16 import OUT, load_forecasts
from order16 import interval, weights
from scipy.special import expit, logit


def pairing(split):
    with np.load(OUT / f"gaplanes-{split}-local.npz") as z:
        r, i, j = z["r"], z["i"], z["j"] - 5
        index(z)
        p = z["forward"]
        reverse = z["reverse"]
    assert len(r) == 201238 and (p > 0).all()
    counts = np.bincount(r)
    assert counts.min() > 0 and counts.max() == 25

    def normalize(a):
        return a / np.bincount(r, weights=a)[r]

    def margins(p):
        return [np.bincount(5 * r + a, weights=p, minlength=len(counts) * 5) for a in [i, j]]

    q = normalize(p)
    t, c = margins(q)
    broken = t[5 * r + i] * c[5 * r + j]
    for u, v in zip(margins(broken), [t, c], strict=True):
        np.testing.assert_allclose(u, v, atol=1e-12)
    options = dict(matched=q, independent=broken, uniform=1 / counts[r], backward=normalize(reverse))
    for a in options.values():
        np.testing.assert_allclose(np.bincount(r, weights=a), 1)
    return r, i, j, p, options


def signals(split):
    r, i, j, _, options = pairing(split)
    key = 25 * r + 5 * i + j
    with np.load(OUT / f"gappairside-{split}-local.npz") as z:
        np.testing.assert_array_equal(key, index(z))
        sides = {
            k: z[k]
            for k in ("geometry", "sight_fire", "steps", "wrong_listener", "forward", "reverse", "lanes_no_steps")
        }
    with np.load(OUT / f"gapreadyfirst-{split}-local.npz") as z:
        np.testing.assert_array_equal(key, index(z))
        sides.update({k: z[k] for k in ("now", "history", "peer")})
    for name, side in sides.items():
        s = 2 * side - 1
        assert (abs(s) <= 1).all()
        a = {k: np.bincount(r, weights=h * s) for k, h in options.items()}
        a["joint_only"] = a["matched"] - a["independent"]
        a["involvement_only"] = a["independent"] - a["uniform"]
        a["reverse_side"] = -a["matched"]
        yield name, a


def main():
    d = load_forecasts()[0]
    y = d.win.to_numpy()
    w = weights(d)
    ids = pd.factorize(d.series)[0]
    output = []
    for split in ["teams", "maps"]:
        forms = dict(signals(split))
        for base, p in references(split, y, w).items():
            before = (p - y) ** 2
            losses = {}
            for model, options in forms.items():
                for assignment, s in options.items():
                    v = expit(logit(p) + 0.16 * s)
                    assert np.isfinite(v).all()
                    losses[model, assignment] = (v - y) ** 2
            for (model, assignment), loss in losses.items():
                delta = before - loss
                value = np.bincount(ids, w * delta)
                keep = ~np.isin(ids, np.argsort(value)[-2:])
                row = dict(
                    split=split,
                    base=base,
                    model=model,
                    assignment=assignment,
                    brier=w @ loss,
                    **interval(d, w, delta),
                    omit_best_two=w[keep] @ delta[keep] / w[keep].sum(),
                )
                for key, ctrl in [
                    ("independent", (model, "independent")),
                    ("uniform", (model, "uniform")),
                    ("geometry", ("geometry", assignment)),
                ]:
                    stats = interval(d, w, losses[ctrl] - loss)
                    row.update({key + "_" + a: b for a, b in stats.items()})
                output.append(row)
    table = pd.DataFrame(output)
    table.to_csv(OUT / "gapallocation.csv", index=False)
    print(
        table.query("base=='candidate' and (assignment=='matched' or model=='history')")
        .iloc[:, :14]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
