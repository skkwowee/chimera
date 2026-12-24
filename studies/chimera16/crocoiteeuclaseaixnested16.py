"""Nested test of whether early blocked-pair risk helps predict the round."""

from functools import partial

import numpy as np
import pandas as pd
from crocoiteeuclaseaixshared16 import collect
from crocoiteeuclaseaixspecific16 import features
from crocoiteeuclaseaixwarning16 import OUT, audit, compare, detail, main
from crocoiteeuclasecalicofit16 import fit
from scipy.special import expit


def context(team, v, u, w):
    out = features(team, v, u, w)
    hp = team[:, -1, :, 0].clip(0).reshape(-1, 2, 5) / 100
    out["state"] = np.c_[(hp > 0).sum(2), hp.sum(2)]
    return out


def risk(x, y, h, tr, series):
    # Outer test gets the full outer training fit. Each training series is excluded from its own risk.
    inner = np.random.default_rng(617).permutation(series.max() + 1)[series] % 4
    masks = np.vstack([tr] + [tr & (inner != i) for i in range(4)])
    sel = np.where(tr, inner + 1, 0)
    assert not masks[sel, np.arange(len(sel))].any()
    assert not masks[:, ~tr].any()
    weights = masks * 500 / masks.sum(1, keepdims=True)
    design = np.c_[np.ones(len(h)), x]
    beta = fit(design, y, h, weights, True)
    raw = np.exp((design * beta[sel[h]]).sum(1))
    total = np.bincount(h, raw)
    return total / (1 + total)


def run(rows, d, k, lag, r, t, u, v, first, lead, y, pred, x, tr, te):
    if lag != 16:
        return
    cache = {}
    collect(cache, d, k, lag, r, t, u, v, first, lead, y, pred, x, tr, te)
    _, _, _, _, _, _, _, _, now, mask, test, ix, h, target, event, _, order = cache[k][0]
    rr = r[ix]
    series = np.unique(d.iloc[rr].series, return_inverse=True)[1]
    rnd, at = np.unique(rr, return_index=True)
    np.testing.assert_array_equal(t[ix][at], np.minimum.reduceat(t[ix], at))
    assert np.all(np.diff(rr) >= 0)
    fold = test[np.searchsorted(h, at)]
    assert not mask[fold, at].any()
    assert (test == fold[np.searchsorted(rnd, rr[h])]).all()
    assert (mask == mask[:, at][:, np.searchsorted(rnd, rr)]).all()
    side = now[np.searchsorted(h, at), 0]
    winner = d.iloc[rnd].win.to_numpy(float)
    win = np.where(side == 0, winner, 1 - winner)
    f = pred["pose_features"]
    state = f["state"][ix[at]]
    own = side.astype(int)
    other = 1 - own
    a = np.arange(len(at))
    base = np.c_[
        side, state[a, own], state[a, other], state[a, own + 2], state[a, other + 2], np.log1p(np.bincount(h)[at])
    ]

    def pool(z):
        out = np.full(len(ix), -np.inf)
        np.maximum.at(out, h, z)
        return out[at]

    direct = np.c_[base, pool(now[:, 7]), pool(-now[:, 3]), pool(now[:, 6])]
    swapped = np.c_[now[:, :7], f["wrong"][order]]
    forecasts = {}
    for outer in np.unique(fold):
        train = mask[outer]
        take = fold == outer
        actual = risk(now, target, h, train, series)[at]
        wrong = risk(swapped, target, h, train, series)[at]
        models = dict(
            state=base,
            direct=direct,
            risk=np.c_[base, actual],
            swap=np.c_[base, wrong],
            both=np.c_[direct, actual],
            control=np.c_[direct, wrong],
        )
        for name, z in models.items():
            design = np.c_[np.ones(len(at)), z]
            coef = fit(design, win, a, train[at][None].astype(float), True)
            forecasts.setdefault(name, np.full(len(at), np.nan))[take] = expit(design[take] @ coef[0])
    assert np.isfinite(list(forecasts.values())).all()
    losses = {name: np.c_[(p - win) ** 2] for name, p in forecasts.items()}
    pairs = [
        ("direct", "state"),
        ("risk", "state"),
        ("risk", "swap"),
        ("both", "direct"),
        ("both", "control"),
        ("risk", "direct"),
    ]
    compare(rows, d, rnd, rnd >= 0, lag, "first_eligible", k[:-1], losses, pairs, ["round_brier"])
    print(
        k, len(at), win.sum(), event[at].sum(), {key: round(val.mean(), 6) for key, val in losses.items()}, flush=True
    )


if __name__ == "__main__":
    rows = []
    main(partial(audit, detail=partial(detail, competition=partial(run, rows), team_features=context)))
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixnested.csv", index=False, float_format="%.10f")
