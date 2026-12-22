"""Ilmenite. Refit personal cue controls for the name-first model.

Prioritize strict development +16. Cross-fit three calibration groups
of series entirely inside each outer training partition. Each inner
model trains all clocks and predicts +16 for held training series.
Duplicate sorting mirrors the gather order in ilmenitenet16.fit.
Only inner fresh and conditional name probabilities go to calibration.
"""

import time

import numpy as np
import pandas as pd
import torch
from history16 import development
from ilmenitenet16 import OUT, SEEDS, SPLITS, encode, features, fit, load, tensor

MAIN = ("deaf", "wrong", "silent", "older")
TEST = ("team", "prior", "static", "audio", "gun", "step", "timing", "rotate")
INNER = ("inner0", "inner1", "inner2")


def path(s, k):
    return OUT / f"ilmeniteowner-{s}-{k}-local.npz"


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    d = development()[0]
    series = pd.factorize(d.series.iloc[z["r"]])[0]
    fold = np.random.default_rng(143).permutation(series.max() + 1)[series] % 3
    quiet = z["live"] & (z["flags"][:, :, 1] == 0)
    args = (tensor(z["live"]), tensor(quiet), tensor(z["win"].astype("f")), tensor(encode(z)))
    for s, choices in [(s, INNER + MAIN) for s in SPLITS] + [("strict", TEST)]:
        for key in choices:
            start = time.monotonic()
            tr, te = z["train_" + s], z["test_" + s]
            inner = key in INNER
            if inner:
                group = fold == INNER.index(key)
                te = tr & group & (z["age"] == 16)
                tr = tr & ~group
                assert not (te & z["test_" + s]).any()
                assert not (tr & z["test_" + s]).any()
            else:
                te = te & (z["age"] == 16)
            assert not (tr & te).any() and te.any(1).all()
            x = tensor(features(z, key))
            p = torch.stack([fit(x, *args, (tr, te), "owner", seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(p[:, :91].sum(1), 1, atol=2e-6)
            row, index = np.where(te)
            order = np.argsort(index)
            u = index[order]
            if inner:
                fresh = p[:, :90].reshape(-1, 5, 3, 6)[:, :, 1:].sum((2, 3))
                np.savez(path(s, key), row=row[order], index=u, fresh=fresh)
            else:
                np.testing.assert_array_equal(u, np.flatnonzero(z["age"] == 16))
                np.savez(path(s, key), r=z["r"][u], tick=z["tick"][u], v=z["v"][u], pred=p)
            print(s, key, len(u), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
