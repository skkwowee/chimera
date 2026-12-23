"""Reserve series within each training fold to estimate calibration.
Outer predictions never enter another fold's recalibration."""

import numpy as np
from crocoiteeuclaseclocknet16 import (
    GRID,
    KIT,
    PAIRS,
    RAYS,
    ROOT,
    development,
    expanded,
    features,
    g,
    predict,
    prepare,
    sample,
    torch,
)

FILE = ROOT / "crocoiteeuclaseclockcal-local.npz"


def nested(train, test, series, seed):
    rng = np.random.default_rng(seed)
    cal = np.zeros_like(train)
    for k, ok in enumerate(train):
        names = np.unique(series[ok])
        keep = rng.permutation(names)[: max(1, len(names) // 4)]
        cal[k] = ok & np.isin(series, keep)
    fold, j = np.where(cal)
    idx = np.r_[np.arange(len(series)), j]
    tr = np.pad(train & ~cal, ((0, 0), (0, len(j))))
    te = np.pad(test, ((0, 0), (0, len(j))))
    te[fold, len(series) + np.arange(len(j))] = True
    assert (te.sum(0) == 1).all() and not (train & test).any()
    for k in range(len(train)):
        assert not np.isin(series[train[k] & ~cal[k]], series[cal[k]]).any()
    return idx, tr, te, fold


def calibrate(p, y, key, prior):
    # Multinomial intercept and shared log-temperature versus no event.
    offset = np.log(p.clip(1e-8)) - np.log((1 - p.sum(1, keepdims=True)).clip(1e-8))
    x = np.zeros((*offset.shape, 3))
    x[:, :, 0] = offset
    x[:, 0, 1] = 1
    x[:, 1, 2] = 1
    if key == "intercept":
        x[:, :, 0] = 0
    beta = np.zeros(3)

    def probs(b):
        scores = offset + (x @ b)
        a = np.exp(scores.clip(-40, 40))
        return a / (1 + a.sum(1, keepdims=True))

    m = len(y)
    for _ in range(12):
        rate = probs(beta)[:m]
        design = x[:m]
        mean = (rate[:, :, None] * design).sum(1)
        hess = (design.reshape(-1, 3).T * rate.ravel()) @ design.reshape(-1, 3) - mean.T @ mean
        grad = ((rate - y)[:, :, None] * design).sum((0, 1))
        change = np.linalg.solve(hess + np.diag(prior), grad + prior * beta)
        beta -= change
        if np.max(abs(change)) < 1e-7:
            break
    return probs(beta)[m:]


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(PAIRS) as a, np.load(GRID) as b, np.load(KIT) as kit, np.load(RAYS) as ray:
        x = expanded(features(a, b, kit, ray)["joint"])
        i = a["s"][a["q"]]
        y = prepare(a)
        ok = a["aid"].repeat(2, 1)
        series = d.series.to_numpy()[z["r"][i]]
    out = {}
    for split, (train, test) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        bag = []
        for seed in (640, 1121, 9145):
            idx, tr, te, fold = nested(train[:, i], test[:, i], series, seed)
            pred = predict(x[idx], y[idx].reshape(len(idx), 10, 6), ok[idx], tr, te).reshape(len(idx), 5, 2, 6)[
                :, :, :, 0
            ]
            rates = pred.sum(1).astype(float)
            n = len(i)
            bank = dict(raw=pred[:n])
            for key in ("intercept", "scale"):
                adjusted = np.zeros_like(rates[:n])
                for k, where in enumerate(test[:, i]):
                    j = np.where(fold == k)[0] + n
                    probs = np.r_[rates[j], rates[:n][where]]
                    adjusted[where] = calibrate(probs, y[idx[j], :, :, 0].sum(1), key, np.array([12, 5, 5]))
                bank[key] = pred[:n] * adjusted[:, None, :] / rates[:n, None, :].clip(1e-12)
            bag.append(bank)
            print(split, seed, flush=True)
        for key in bag[0]:
            out[split + "_" + key] = np.mean([b[key] for b in bag], axis=0)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
