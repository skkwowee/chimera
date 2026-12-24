"""Calibrate just the selected replay forecasts on training-only inner calls."""

import numpy as np
from crocoiteeuclasevoilerace16 import data, designs, fit, folds, read, spool, store
from scipy.optimize import minimize
from scipy.special import expit, logit


def main():
    b, d, *_ = data()
    o = read("data", spool)
    g = read("grid", store)
    z = read("race", store)
    x = dict(designs(g))["now"]
    ix = g["ix"]
    h = g["h"]
    r = o["r"][ix]
    series = d.series.to_numpy()[r]
    inner = (
        np.random.default_rng(2509).permutation(len(np.unique(series)))[np.unique(series, return_inverse=True)[1]] % 3
    )
    y = z["y"][:, 2]

    out = {}
    for k, tr, te in folds(b, o["src"][ix]):
        raw = z[k + "now"][:, 2]
        tick = o["tick"][ix[h]]
        calibrated = {cut: raw.copy() for cut in [0.1, 0.2, 0.3, 0.4]}
        for fold, mask in enumerate(tr):
            if not np.any(te == fold):
                continue
            assert not (mask & (te == fold)).any()
            train = mask[None, :] & (np.arange(3)[:, None] != inner)
            pred = fit(x, y, h, r, train, inner)
            for cut in calibrated:
                a = np.flatnonzero(mask[h] & (pred >= cut))
                order = a[np.lexsort((-pred[a], tick[a], r[h[a]]))]
                pick = order[np.unique(r[h[order]], return_index=True)[1]]

                def score(p, pick=pick, pred=pred):
                    l = p[0] + p[1] * logit(pred[pick])
                    return (np.logaddexp(0, l) - l * y[pick]).sum() + 2 * (p[0] ** 2 + (p[1] - 1) ** 2)

                model = minimize(score, [0.0, 1.0], bounds=[(-3, 3), (0.1, 2)])
                assert model.success
                test = te[h] == fold
                calibrated[cut][test] = expit(model.x[0] + model.x[1] * logit(raw[test]))
        for cut in calibrated:
            out[k + str(cut)] = calibrated[cut]
        out[k + "raw"] = raw

    np.savez(store("select"), **out)


if __name__ == "__main__":
    main()
