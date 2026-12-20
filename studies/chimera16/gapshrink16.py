"""First-frame sensitivity to regularization, with fold-local residualization.
Compare the fitted feature, its state-predictable component and the component
orthogonal to training state. Also zero its standardized coefficient after fit.
"""

import numpy as np
import pandas as pd
from gaprefit16 import design
from history16 import OUT, folds
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d, n, r, _, age, state, bank = design()
    r, state, signal = r[age == 0], state[age == 0], bank["lag1"][age == 0]
    y = d.win.to_numpy()[r]
    use = r < n
    assert use.sum() == 772
    group = pd.factorize(d.series.iloc[r[use]])[0]
    m = group.max() + 1
    w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
    rows = []
    for split in ("teams", "maps"):
        for archive in ("expanded", "extra", "scored"):
            for c in (0.003, 0.03, 0.3, 3):
                pred = {k: np.full(len(r), np.nan) for k in ("state", "lag", "residual", "proxy", "removed")}
                coef = {k: np.zeros(len(r)) for k in pred}
                for _, _, tr, te in folds(d, split == "maps"):
                    a, b = np.isin(r, tr), np.isin(r, te)
                    if archive == "extra":
                        a &= ~use
                    if archive == "scored":
                        a &= use
                    if not b.any():
                        continue
                    assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
                    x = StandardScaler().fit(state[a]).transform(state)
                    v = np.c_[np.ones(len(x)), x]
                    proxy = v @ np.linalg.lstsq(v[a], signal[a], rcond=None)[0]
                    for key, feat in dict(state=None, lag=signal, residual=signal - proxy, proxy=proxy).items():
                        z = x if feat is None else np.c_[x, (feat - feat[a].mean()) / feat[a].std()]
                        fit = LogisticRegression(C=c, max_iter=500).fit(z[a], y[a])
                        assert fit.n_iter_.max() < 500 and np.isnan(pred[key][b]).all()
                        pred[key][b] = fit.predict_proba(z[b])[:, 1]
                        if feat is not None:
                            coef[key][b] = fit.coef_[0, -1]
                        if key == "lag":
                            neutral = z[b].copy()
                            neutral[:, -1] = 0
                            pred["removed"][b] = fit.predict_proba(neutral)[:, 1]
                if c == 0.03:
                    old = np.load(OUT / f"gaprefit-{split}-first-{archive}-local.npz")
                    np.testing.assert_array_equal(old["r"], r[use])
                    np.testing.assert_allclose(old["lag1"], pred["lag"][use], atol=1e-6)
                for key, p in pred.items():
                    assert np.isfinite(p[use]).all()
                    err = (p[use] - y[use]) ** 2
                    for ref in ("state", "lag"):
                        diff = (pred[ref][use] - y[use]) ** 2 - err
                        boot = w @ np.bincount(group, diff) / (w @ np.bincount(group))
                        rows.append(
                            dict(
                                split=split,
                                archive=archive,
                                c=c,
                                model=key,
                                ref=ref,
                                coef=coef[key][use].mean(),
                                brier=err.mean(),
                                gain=diff.mean(),
                                low=np.quantile(boot, 0.025),
                                high=np.quantile(boot, 0.975),
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapshrink.csv", index=False)
    print(
        df.query("split=='maps' and archive!='scored' and ref=='state' and (model=='lag' or c==0.03)")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
