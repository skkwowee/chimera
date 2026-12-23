"""Diagnostic Brier accounting. The realized sequence is a scoring target only."""

import numpy as np
import pandas as pd
from crocoiteeuclasecordmix16 import OUT, SPLITS, B, bow, load, path, score, shift, splice, table, truth, units


def account(y, old, new, real):
    delta = new - old
    alignment = 2 * delta * (real - old)
    residual = 2 * delta * (y - real)
    penalty = delta**2
    gain = (old - y) ** 2 - (new - y) ** 2
    np.testing.assert_allclose(gain, alignment + residual - penalty, atol=1e-12)
    return np.c_[alignment, residual, penalty, alignment - penalty, gain, abs(delta)]


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, t, valid = truth(b)
    with np.load(path("data")) as f:
        keep = f["32_valid"] & valid
    rows = []
    with np.load(bow("law")) as bank, np.load(bow("pool")) as pooled, np.load(bow("price")) as anchor:
        for split in SPLITS:
            key = split + "_"
            price = table(b, split, label, keep)
            real = price[np.arange(len(label)), label]
            base = anchor[key + "base"]
            raw = anchor[key + "raw"]
            groups = units(
                dict(r=ids),
                r,
                dict(all=keep, close=keep & (abs(base - 0.5) < 0.25), edge=keep & (abs(base - 0.5) >= 0.25)),
            )
            cue = bank[key + "cue"] @ B
            np.testing.assert_allclose(raw, (price * cue).sum(1))
            pooled_law = pooled[key + "partial"] @ B
            models = dict(partial=pooled_law, stale=bank[key + "stale"] @ B, **dict(splice(cue, pooled_law)))
            for kind, old in (("raw", raw), ("anchor", base)):
                vals = {"zero": np.zeros((len(label), 6))}
                for name, p in models.items():
                    new = (price * p).sum(1)
                    if kind == "anchor":
                        new = shift(base, new, raw, 1)
                    vals[name] = account(b["win"], old, new, real)
                score(
                    rows,
                    d,
                    groups,
                    split,
                    kind,
                    vals,
                    ["alignment", "residual", "penalty", "proxy_gain", "win_gain", "abs_move"],
                    "zero",
                )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecordresid.csv", index=False, float_format="%.12f")


if __name__ == "__main__":
    main()
