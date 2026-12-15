"""Retrospective weighted isotonic decomposition and a score distribution control."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from checktiming15 import load
from sixscene15 import change, update
from sklearn.isotonic import IsotonicRegression
from swing15 import DEST, load_forecasts, weights
from timing15 import MODES


def decompose(y, w, p):
    fit = IsotonicRegression().fit_transform(p, y, sample_weight=w)
    unc = w @ (y - w @ y) ** 2
    raw = w @ (y - p) ** 2
    best = w @ (y - fit) ** 2
    mcb = raw - best
    dsc = unc - best
    assert min(mcb, dsc) > -1e-10
    np.testing.assert_allclose(raw, unc - dsc + mcb)
    return dict(brier=raw, uncertainty=unc, miscalibration=mcb, discrimination=dsc)


def align(p, target, w):
    def order(a):
        idx = np.argsort(a, kind="stable")
        return idx, np.cumsum(w[idx]) - w[idx] / 2

    ip, x = order(p)
    it, z = order(target)
    result = np.empty_like(p)
    result[ip] = np.interp(x, z, target[it])
    assert (np.diff(result[ip]) >= 0).all()
    return result


def main():
    d, y, m = load_forecasts()
    valid = y < 3
    base = construct(m["candidate"])["both"]
    first = load("timing", MODES, "equal")
    second = load("repeattiming", MODES, "repeatequal")
    probs = {}
    for k, v in first.items():
        a = np.concatenate([v, second[k]])
        probs[k] = change(update(base, a[:, :, [0, 2]].sum(2)))[valid]
    frame = d[valid]
    truth = (y[valid] != 1).astype(int)
    w = weights(frame)
    probs["timing_ranks"] = align(probs["both"], probs["control"], w)
    probs["control_ranks"] = align(probs["control"], probs["both"], w)
    result = contrasts(frame, truth, probs)
    rows = []
    for k, p in probs.items():
        for omitted in ["none", *sorted(frame.series.unique())]:
            use = frame.series.to_numpy() != omitted if omitted != "none" else np.ones(len(frame), bool)
            rows.append(dict(recipe=k, omitted=omitted, **decompose(truth[use], w[use] / w[use].sum(), p[use])))
    table = pd.DataFrame(rows)
    full = table.query("omitted=='none'")
    np.testing.assert_allclose(full.brier, result.brier, atol=1e-10)
    table.to_csv(DEST / "timingcal_decomposition.csv", index=False)
    result.to_csv(DEST / "timingcal_rank.csv", index=False)
    print(full.round(7).to_string(index=False))
    print(result[["recipe", "gain", "lower", "upper", "improved"]].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
