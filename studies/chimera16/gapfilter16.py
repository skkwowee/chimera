"""Training-only diagnostic for changes in the first-frame aim association.
No held labels or predictive claims. Weight excluded-team folds by test size.
"""

import numpy as np
import pandas as pd
from gaprefit16 import design
from history16 import OUT, folds
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d, n, r, _, age, state, bank = design()
    x = np.c_[state[age == 0], bank["lag1"][age == 0]]
    r = r[age == 0]
    y = d.win.to_numpy()[r]
    rows = []
    for split in ("all_extra", "teams", "maps"):
        record = []
        parts = [(None, None, r[r >= n], r[r < n])] if split == "all_extra" else folds(d, split == "maps")
        for _, _, tr, te in parts:
            a = (r >= n) & np.isin(r, tr)
            count = np.isin(r, te).sum()
            if not count:
                continue
            v = StandardScaler().fit_transform(x[a])
            ctrl = np.c_[np.ones(a.sum()), v[:, :-1]]
            values = np.c_[v[:, -1], y[a]]
            u, b = (values - ctrl @ np.linalg.lstsq(ctrl, values, rcond=None)[0]).T
            model = LogisticRegression(C=0.03, max_iter=500).fit(v, y[a])
            assert model.n_iter_.max() < 500
            record.append([count, a.sum(), u @ b / len(u) / u.std(), model.coef_[0, -1]])
        weights, size, slope, beta = np.asarray(record).T
        assert weights.sum() == 772
        rows.append(
            dict(
                split=split,
                folds=len(record),
                train=np.average(size, weights=weights),
                slope=np.average(slope, weights=weights),
                coef=np.average(beta, weights=weights),
                minimum=beta.min(),
                maximum=beta.max(),
                negative=weights[beta < 0].sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapfilter.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
