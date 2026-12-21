"""Development feature bank and outer-fold offsets for ten-player nets.

Only the injury tick and its prefix enter features. Compare every held
roster offset against deltavalue16 before releasing the bank. Inside a
fold, the neural correction trains against the fitted roster predictor's
in-sample residual. No feature references the outcomes of another fold.
Local files contain every actor and stay outside source control.
"""

import numpy as np
import pandas as pd
from deltagrid16 import read
from deltarisk16 import SPLITS, design, labels
from deltatrade16 import opportunity
from deltavalue16 import context, path
from estuaryvalue16 import standard
from history16 import OUT, development, load_forecasts
from inletrole16 import fit, intercept
from scipy.special import expit
from volleyfirst16 import folds


def prepare(z):
    blocks, _ = design(z)
    with np.load(OUT / "deltatrade-local.npz") as f:
        np.testing.assert_array_equal(f["tick"], z["tick"])
        np.testing.assert_array_equal(f["r"], z["r"])
        blocks["trade"] = opportunity(z, f["age"], False)
    y = labels(z)
    live = z["live"]
    x = dict(live=live, labels=y, **{k: z[k] for k in ["r", "tick", "i", "j"]})
    for k, v in blocks.items():
        mat = np.zeros((*live.shape, v.shape[-1]), np.float32)
        mat[live] = v
        x[k] = mat
    return x


def main():
    d, h = development()[:2]
    z = read()
    raw, here, geo, vital, _ = context(d, h, z)
    r = z["r"]
    y = d.win.to_numpy(float)
    out = prepare(z)
    rows = []
    for split in SPLITS:
        use0, groups = folds(d, np.arange(len(d)), len(load_forecasts()[0]), split)
        use = use0[r]
        train, test, offset = [], [], []
        for aa, bb in groups:
            a, b = aa[r], bb[r]
            if not b.any():
                continue
            xx = raw[aa]
            mu = xx.mean(0)
            sd = xx.std(0).clip(0.05)
            co = fit(intercept((xx - mu) / sd), y[aa], 120)
            prior = intercept(((here - mu) / sd).clip(-8, 8)) @ co
            base = intercept(np.c_[prior, 0.45 * standard(here, a), 0.55 * standard(geo, a), 0.35 * standard(vital, a)])
            beta = fit(base[a], y[r[a]], 140, prior[a])
            train.append(a)
            test.append(b)
            offset.append(prior + base @ beta)
        train, test, offset = map(np.asarray, [train, test, offset])
        assert not (train & test).any()
        np.testing.assert_array_equal(test.sum(0), use)
        held = expit((offset * test).sum(0)[use])
        with np.load(path(split)) as f:
            np.testing.assert_array_equal(r[use], f["r"])
            np.testing.assert_allclose(held, f["base"], atol=1e-8)
        out.update({split + "_train": train, split + "_test": test, split + "_offset": offset.astype("f")})
        rows.append(
            dict(
                split=split,
                folds=len(train),
                n=use.sum(),
                players=z["live"][use].sum(),
                min_train=train.sum(1).min(),
                max_train=train.sum(1).max(),
                brier=((held - y[r[use]]) ** 2).mean(),
            )
        )
        print(rows[-1], flush=True)
    np.savez(OUT / "estuarybank-local.npz", **out, win=y[r].astype("f"))
    pd.DataFrame(rows).to_csv(OUT / "estuarybank.csv", index=False)


if __name__ == "__main__":
    main()
