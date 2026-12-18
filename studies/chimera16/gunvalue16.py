"""Evaluate pooled and type-specific first damage forecasts on development folds."""

import numpy as np
import pandas as pd
from firstrike16 import I, J, design, labels
from gunrace16 import outcomes
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def values(d, h, valid, full, split, n):
    state = context(d, h)[0]
    direct = design(h)[1]["social"]
    mass = full[:, :100].reshape(-1, 50, 2)
    r, e, c = np.where(mass > 0)
    y = d.win.to_numpy()
    sign = np.where(I < 5, 1.0, -1.0)
    features = np.dstack([direct, direct * sign[None, :, None]])
    result = np.full((n, 50, 2), np.nan)
    for _, _, tr, te in folds(d, split == "maps"):
        use = np.isin(r, tr)
        a, b, k = r[use], e[use], c[use]
        assert valid[a, b].all()
        # Contrast gun hits with other hits. Allow a distinct signed shift by attacker side.
        x = np.column_stack([state[a], features[a, b], k, k * sign[b]])
        model = LogisticRegression(C=0.25, max_iter=400).fit(x, y[a], sample_weight=mass[a, b, k])
        beta = model.coef_[0]
        offset = state[te] @ beta[: state.shape[1]] + model.intercept_[0]
        baseline = offset[:, None] + features[te] @ beta[state.shape[1] : -2]
        result[te, :, 0] = expit(baseline)
        result[te, :, 1] = expit(baseline + beta[-2] + sign * beta[-1])
    assert np.isfinite(result).all()
    return result


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    full = outcomes(valid)
    pooled = labels(valid, 320)[:n]
    w = weights(dev)
    win = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        ref = np.load(OUT / f"firepool-{split}-local.npz")["joint"]
        probs = np.load(OUT / f"gunrace-{split}-local.npz")
        v = values(d, h, valid, full, split, n)
        # Preserve per-pair type mix from the split model when updating pooled mass only.
        q = probs["split"][:, :100].reshape(n, 50, 2)
        mix = q / q.sum(2, keepdims=True).clip(min=1e-30)
        avg = (v * mix).sum(2)
        for name in ("original", "split", "hidden", "peer", "pool_hidden", "pool_peer"):
            if name == "original" or name.startswith("pool_"):
                flat = ref if name == "original" else np.load(OUT / f"gunpool-{split}-local.npz")[name[5:]]
                typed = np.nan
            else:
                p = probs[name]
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                z = p[:, :100].reshape(n, 50, 2)
                flat = np.column_stack([z.sum(2), p[:, 100]])
                typed = w @ ((p - full[:n]) ** 2).sum(1)
            assert flat[:, :50][~valid[:n]].max() < 1e-7
            loss = ((flat - pooled) ** 2).sum(1)
            np.testing.assert_allclose(flat.sum(1), 1, atol=1e-6)
            base = ((ref - pooled) ** 2).sum(1)
            # Anchor at incumbent for no damage. Vary only the change in predicted event mass.
            delta = ((flat[:, :50] - ref[:, :50]) * (avg - pred[:, None])).sum(1)
            shift = np.zeros(n) if np.isnan(typed) else ((z - flat[:, :50, None] * mix) * v).sum((1, 2))
            for key, update in (("pooled", delta), ("typed", delta + shift)):
                if key == "typed" and (np.isnan(typed) or name == "split"):
                    continue
                forecast = np.clip(pred + update, 0, 1)
                rows.append(
                    dict(
                        split=split,
                        mode=name,
                        value=key,
                        damage=w @ loss,
                        damage_gain=w @ (base - loss),
                        **{"damage_" + k: v for k, v in interval(dev, w, base - loss).items() if k != "gain"},
                        typed_brier=typed,
                        **score(forecast, win, w),
                        **interval(dev, w, (pred - win) ** 2 - (forecast - win) ** 2),
                    )
                )
    df = pd.DataFrame(rows)
    print(
        df[
            ["split", "mode", "value", "damage", "typed_brier", "brier", "ece", "gain", "lower", "upper", "improved"]
        ].to_string(index=False)
    )
    df.to_csv(OUT / "gunvalue.csv", index=False)


if __name__ == "__main__":
    main()
