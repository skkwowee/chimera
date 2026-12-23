"""Nested direct winner forecasts for calibration. Inner folds hold out
whole series inside each allowed training set. Never use predictions from
the other outer folds to train a calibrator."""

import numpy as np
from crocoitecoralprice16 import FEED, ROOT, ROUTE, design, development, g, sample, torch
from crocoitejasperprice16 import solve, units

FILE = ROOT / "crocoiteazuritenest-local.npz"


def predict(state, y, tr, te, ix):
    out = np.zeros((len(tr), len(ix)), dtype="f")
    x = units(state)
    y = units(y)[None, :, None]
    for lo in range(0, len(tr), 10):
        w = units(tr[lo : lo + 10])[:, :, None]
        mu = w.transpose(1, 2) @ x / w.sum(1, keepdim=True)
        sd = (((x - mu) ** 2 * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)).sqrt().clamp_min(0.025)
        mat = torch.cat([torch.ones_like(w), ((x - mu) / sd).clamp(-5, 5)], 2)
        beta = solve(mat, y, w, 120)
        p = (mat @ beta).sigmoid().squeeze(2).cpu().numpy()
        out[lo : lo + len(w)] = p[:, ix] * te[lo : lo + len(w)][:, ix]
    return out


def main(seed=71, folds=4, output=FILE):
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(FEED) as a, np.load(ROUTE) as b:
        s = a["s"]
        ix = b["ix"]
        np.testing.assert_array_equal(s[ix], b["s"])
        x = design(z, a, "sortless")
        y = a["y"][:, 4]
        np.testing.assert_array_equal(y[ix], b["y"][:, 4])
        frame = d.iloc[z["r"][s]]
        series = frame.groupby("series").ngroup().to_numpy()
        tags = np.random.default_rng(seed).permutation(series.max() + 1)[series] % folds
        out = dict(s=s[ix], tags=tags[ix])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            train, test = tr[:, s], te[:, s]
            assert not (train & test).any()
            held = predict(x, y, train, test, ix).sum(0)
            inner = np.zeros_like(train[:, ix], dtype="f")
            for k in range(folds):
                keep = tags != k
                inner += predict(x, y, train & keep, train & ~keep, ix)
            np.testing.assert_array_equal(inner > 0, train[:, ix])
            assert (held > 0).all()
            out[split + "_direct"] = held
            out[split + "_inner"] = inner
            print(split, inner.shape, flush=True)
    np.savez(output, **out)


if __name__ == "__main__":
    main()
