"""Split CT overlap by signs relative to uniform living-defender shares.
First sign refers to T orientation mass received, second to CT orientation
mass supplied. Terms retain signs. Only positive maxima are classified.
A high share need not imply absolute alignment, rendered sight, or intent.
Pool descriptions are unadjusted. Refit results always score the original
development subset using expanded or extra-only training as indicated.
"""

import numpy as np
import pandas as pd
from gapcross16 import tables
from gapdefend16 import evaluate
from gaprefit16 import OUT, design, development
from gaptriad16 import triads


def main():
    d, n, r, _, age, state, bank = design()
    ix = age == 0
    r = r[ix]
    y = d.win.to_numpy()[r].astype(float)
    hist = development()[1][r]
    live, count, _, a, b = tables(hist)
    floor = live[:, 5:] / count[:, 1:]

    def relative(x):
        return x.sum(1) / x.sum((1, 2))[:, None] - floor

    u, v = relative(a), relative(b)
    alpha = a.sum((1, 2)) / (a + b).sum((1, 2))
    product = (2 * alpha * (1 - alpha))[:, None] * u * v
    signs = dict(
        high_high=(u > 0) & (v > 0), low_low=(u < 0) & (v < 0), high_low=(u > 0) & (v < 0), low_high=(u < 0) & (v > 0)
    )
    terms = {k: np.where(m, product, 0).sum(1) for k, m in signs.items()}
    peak = product.max(1)
    positive = peak > 0
    winners = {k: (m & (product == peak[:, None])).any(1) & positive for k, m in signs.items()}
    hh = winners["high_high"]
    ll = winners["low_low"]
    assert np.array_equal(positive, hh | ll)
    tri = triads(hist)
    np.testing.assert_allclose(sum(terms.values()), tri["cross_CT"], atol=1e-12)
    np.testing.assert_allclose(peak, tri["largest_CT"], atol=1e-12)
    signals = {k: tri[k] for k in ["mixed", "cross_CT", "largest_CT", "distance"]}
    signals.update(
        motion=bank["motion"][ix],
        **terms,
        max_high=np.where(signs["high_high"], product, 0).max(1),
        max_low=np.where(signs["low_low"], product, 0).max(1),
        separate=np.column_stack(list(terms.values())),
    )
    info = []
    for name, s in signals.items():
        row = dict(model=name)
        for pool, m in [("scored", r < n), ("extra", r >= n)]:
            if s.ndim == 1:
                sig = s[m]
                row[pool + "_corr"] = np.corrcoef(sig, y[m])[0, 1]
                row[pool + "_slope"] = np.mean((sig - sig.mean()) * y[m]) / sig.std()
            if name == "largest_CT":
                for label, q in dict(
                    all=m,
                    high=hh & ~ll,
                    low=ll & ~hh,
                    tie=ll & hh,
                    nonpositive=~positive,
                    positive_cross_high=(tri["cross_CT"] > 0) & hh & ~ll,
                    positive_cross_low=(tri["cross_CT"] > 0) & ll & ~hh,
                ).items():
                    take = m & q
                    row[pool + "_" + label] = take.sum()
                    row[pool + "_" + label + "_wins"] = y[take].sum()
        info.append(row)
    desc = pd.DataFrame(info)
    print(desc.query("model=='largest_CT'").to_string(index=False), flush=True)
    out = evaluate(d, n, r, state[ix], signals).merge(desc, on="model", validate="many_to_one")
    out.to_csv(OUT / "gapsign.csv", index=False)
    print(
        out.query("split=='maps'")[["archive", "model", "beta", "gain", "low", "high", "scored_corr", "extra_corr"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
