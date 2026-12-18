"""Hold projected first losses and return kills fixed while changing helper health."""

import numpy as np
import pandas as pd
from escapescore16 import GROUP, health
from fallvalue16 import value_inputs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, sequence, weights
from pathtrade16 import C, I, truth
from routescore16 import forecast
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def assignments(h, valid):
    hp = h[:, -1, C, 5] / 100
    ok = (hp > 0) & valid[..., None]
    mean = (hp * ok).sum(2, keepdims=True) / ok.sum(2, keepdims=True).clip(min=1)
    own = (hp - mean) * ok
    perm = np.broadcast_to(np.arange(4), ok.shape).copy()
    for step in (3, 2, 1):
        idx = (np.arange(4) + step) % 4
        perm = np.where(ok & ok[:, :, idx], idx, perm)
    alt = dict(
        actual=own,
        forward=np.take_along_axis(own, perm, 2),
        reverse=np.take_along_axis(own, perm.argsort(2), 2),
        mean=own * 0,
    )
    for key in ("forward", "reverse"):
        np.testing.assert_array_equal(np.sort(alt[key], 2), np.sort(own, 2))
        assert not alt[key][~ok].any()
    return ok, alt


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    valid, r, e, state, x = value_inputs(d, h)
    ok, alt = assignments(h, valid)
    a, b, target = truth(valid, ok)
    np.testing.assert_array_equal(a, r)
    np.testing.assert_array_equal(b, e)
    resp = target[r, e, :4]
    trade = resp.sum(1)
    sign = np.where(I < 5, 1.0, -1.0)
    obs = np.c_[
        state[r], x[r, e], x[r, e] * sign[e, None], trade * sign[e], (resp * alt["actual"][r, e]).sum(1) * sign[e]
    ]
    rows = []
    for split in ("teams", "maps"):
        base = health(split)
        p = forecast(split, {"hp": base}, np.arange(n), np.eye(8)[sequence()[:n]])[0]["hp"]
        joint = np.load(OUT / f"fallcredit-{split}-local.npz")["joint"].reshape(n, 2, 25)
        joint = joint / joint.sum(2, keepdims=True) * base[:, GROUP].sum(2)[:, ::-1, None]
        np.testing.assert_allclose(joint.sum((1, 2)), base[:, 1:7].sum(1))
        reply = np.load(OUT / f"pathtrade-{split}-local.npz")["forward"].astype(float)
        mass = joint.reshape(n, 50, 1) * reply
        assert mass[~ok[:n]].max() < 1e-9
        risk = {k: np.zeros(n) for k in alt}
        diagnostic = {k: np.full(n, np.nan) for k in alt}
        for _, _, tr, te in folds(d, split == "maps"):
            assert not np.intersect1d(tr, te).size
            use = np.isin(r, tr)
            model = LogisticRegression(C=0.25, max_iter=500).fit(obs[use], y[r[use]])
            beta = model.coef_[0]
            l = state.shape[1]
            m = x.shape[2]
            z = (
                (state[te] @ beta[:l] + model.intercept_[0])[:, None]
                + x[te] @ beta[l : l + m]
                + (x[te] @ beta[l + m : l + 2 * m] + beta[-2]) * sign
            )
            test = np.isin(r, te) & (trade > 0)
            ix, k = r[test], e[test]
            for name, v in alt.items():
                adj = expit(z[..., None] + beta[-1] * sign[None, :, None] * v[te]) - expit(z[..., None])
                risk[name][te] = (adj * mass[te]).sum((1, 2))
                diagnostic[name][ix] = expit(
                    obs[test, :-1] @ beta[:-1]
                    + model.intercept_[0]
                    + beta[-1] * sign[k] * (resp[test] * v[ix, k]).sum(1)
                )
        np.testing.assert_allclose(risk["mean"], 0)
        ix = r[(r < n) & (trade > 0)]
        for task, frame, probs in [
            ("observed_trade", dev.iloc[ix], {k: v[ix] for k, v in diagnostic.items()}),
            ("forecast", dev, {k: np.clip(p + v, 0, 1) for k, v in risk.items()}),
        ]:
            w = weights(frame)
            t = frame.win.to_numpy()
            actual = probs["actual"]
            for name, control in probs.items():
                if name == "actual":
                    continue
                assert np.isfinite(actual + control).all()
                u = (control - t) ** 2
                v = (actual - t) ** 2
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        windows=len(frame),
                        control=name,
                        reference=w @ u,
                        brier=w @ v,
                        ece=score(actual, t, w)["ece"],
                        abs_pp=100 * w @ abs(actual - control),
                        **interval(frame, w, u - v),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "reservehp.csv", index=False)


if __name__ == "__main__":
    main()
