"""Inner three-way series holdouts for calibrators. Keep outer exclusions throughout."""

import numpy as np
from crocoiteeuclaseavignonnet16 import BASE, JOINT, cache, data, fit, folds, read, targets, weave


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    r = a["r"]
    y = targets(a)
    z = read("field", cache)
    x = np.concatenate([z[k] for k in (BASE + " signal").split()], 1)
    series, group = np.unique(d.series.to_numpy()[r], return_inverse=True)
    inner = np.random.default_rng(423).permutation(len(series))[group] % 3
    out = {}
    for k, tr, te in folds(b, a["src"]):
        assert not tr[te, np.arange(len(r))].any()
        p = np.zeros((*tr.shape, 8), "f")
        for j in range(3):
            keep = inner != j
            train = tr & keep
            assert train.sum(1).min() > 0
            assert not train[:, ~keep].any()
            q = fit(x, y, r, train, te, JOINT, 29, (100,), collect=True)[100]
            p[:, ~keep] = q[:, ~keep, :8]
        assert np.isfinite(p).all()
        out[k + "inner"] = p
        out[k + "outer"] = fit(x, y, r, tr, te, JOINT, 29, (100,))[100][:, :8]
        print(k, flush=True)
    np.savez(cache("nested"), **out)


if __name__ == "__main__":
    main()
