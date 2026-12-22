"""Rhodonite. How much does the joint survival forecast move T odds?

Refit logistic T win prices in strict development training folds.
Each of eight paths has a shooting side and survival state after the
first unique hit. The ninth is no unique hit. Transfer half the change
in expected price from direct to exchange to Chrysoberyl Sequence.
Hold side masses fixed for a fate-only update. Primary strict equally
weighted preplant rounds. Truth is used only on training rows and in
the explicit retrospective diagnostic. Overlapping clocks and fixed
predictions in series resampling.
"""

import numpy as np
import pandas as pd
from cobaltiteprice16 import anchor, expit, fit, intercept, rounds, scale
from rhodonitefire16 import OUT, path, read


def main():
    o = read()
    z, u, base, start, count = anchor()
    np.testing.assert_array_equal(o["u"], u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    np.testing.assert_array_equal(y, o["win"])
    with np.load(path("fire")) as f:
        np.testing.assert_array_equal(f["u"], u)

        def law(k):
            a = f["strict_" + k].astype(float) / 65535
            return a / a.sum((1, 2), keepdims=True).clip(1)

        seq, plain, direct = map(law, ["exchange", "plain", "direct"])
    n = len(u)
    truth = (o["a"][:, None, None] // 5 == np.arange(2)[None, :, None]) & (o["state"][:, None, None] == np.arange(4))
    assert np.array_equal(truth.sum((1, 2)), o["ok"])
    ctx = np.c_[np.ones(n), count[:, 0] - count[:, 1], count == 1, count.min(1) / 3]
    label = (truth.reshape(n, 8, 1) * ctx[:, None]).reshape(n, -1)
    prices = np.full((n, 2, 4), np.nan)
    for tr, te in zip(*z["strict"], strict=True):
        t, v = tr[u], te[u]
        a = intercept(scale(base, t))
        w = fit(np.c_[a[t], 3 * label[t]], y[t], 180)
        at = (a[v] @ w[: a.shape[1]])[:, None]
        diff = ctx[v] @ w[a.shape[1] :].reshape(8, -1).T
        prices[v] = (expit(at + 3 * diff) - expit(at)).reshape(-1, 2, 4)
    assert np.isfinite(prices).all()

    def transfer(p):
        return (start + 0.5 * ((p - direct) * prices).sum((1, 2))).clip(0, 1)

    def replace(p, q):
        m = q.sum(2, keepdims=True)
        return np.where(m > 0, q * (p.sum(2, keepdims=True) / m.clip(1.0e-10)), p)

    outputs = dict(
        anchor=start,
        exchange=transfer(seq),
        plain=transfer(plain),
        side=transfer(replace(seq, direct)),
        fate=transfer(replace(direct, seq)),
        swap=transfer(seq[..., [0, 2, 1, 3]]),
        hindsight=transfer(truth),
    )
    rows = []
    for k in outputs:
        if k == "anchor":
            continue
        for ref in ["anchor"] + (["plain", "side", "swap"] if k == "exchange" else []):
            for tag, use in dict(all=np.ones(n, bool), lull=o["age"].min(1) >= 16).items():
                rounds(rows, "strict", use, tag, outputs, k, ref, y, fr, o["r"])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rhodoniteprice.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
