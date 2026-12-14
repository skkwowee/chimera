"""Recompute the development comparison from the two compact refits."""

import numpy as np
import pandas as pd
from refitscene15 import verify
from robust15 import outcomes
from sixscene15 import change
from swing15 import DEST, load_forecasts, score, weights


def main():
    d, y, m = load_forecasts()
    ref = m["candidate"]
    baseline = ref["endpoint"].astype(float)
    final = verify(np.load(DEST / "refitfine-partial.npy"))
    np.testing.assert_allclose(final.sum(1), 1, atol=1e-6)
    assert np.all((final >= 0) & (final <= 1))
    old = outcomes(baseline, y, ref)
    new = outcomes(final, y)
    win = np.square(ref["win"][:, 1].astype(float) - d.win.to_numpy())
    old["win"] = new["win"] = win
    rows = []
    for k in old:
        mask = {"change": y < 3, "direction": np.isin(y, [0, 2])}.get(k, np.ones(len(y), bool))
        f = d[mask]
        w = weights(f)
        a, b = old[k][mask], new[k][mask]
        gain = pd.Series(w * (a - b)).groupby(f.series.to_numpy()).sum() * 16
        assert len(gain) == 16
        lo, hi = np.quantile(np.random.default_rng(1515).choice(gain.to_numpy(), (20000, 16)).mean(1), [0.025, 0.975])
        np.testing.assert_allclose(gain.mean(), w @ a - w @ b, atol=1e-10)
        rows.append(
            dict(
                task=k,
                windows=mask.sum(),
                pool18=w @ a,
                chimera15=w @ b,
                gain=gain.mean(),
                relative=gain.mean() / (w @ a),
                lower=lo,
                upper=hi,
                improved=(gain > 0).sum(),
            )
        )
    result = pd.DataFrame(rows)
    result.to_csv(DEST / "scorecard.csv", index=False)
    print(result.round(6).to_string(index=False))
    mask = y < 3
    operating = []
    for key, p in [("pool18", baseline), ("chimera15", final)]:
        metrics = score(d[mask], (y[mask] != 1).astype(int), change(p)[mask])
        operating.append(dict(model=key, endpoint_accuracy=weights(d) @ (p.argmax(1) == y), **metrics))
    table = pd.DataFrame(operating)
    table.to_csv(DEST / "scorecard_change.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
