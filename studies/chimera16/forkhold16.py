"""Apply half the defender-position contrast directly to HP plus postplant route."""

import numpy as np
import pandas as pd
from forkscore16 import (
    OUT,
    LogisticRegression,
    build,
    correction,
    development,
    folds,
    forecast,
    health,
    load_forecasts,
    sequence,
    weights,
)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, x = build(d, h)
    test = ix[ix < n]
    np.testing.assert_array_equal(ix[: len(test)], test)
    sub = dev.iloc[test].reset_index(drop=True)
    keys = ["series", "demo", "round"]
    first = (sub.seconds == sub.groupby(keys).seconds.transform("min")).to_numpy()
    assert first.sum() == sub.groupby(keys).ngroups
    y = d.win.to_numpy()
    np.testing.assert_array_equal(y[:n], dev.win)
    ref = pd.read_csv(OUT / "forkscore.csv")
    rows = []
    for split in ("teams", "maps"):
        base = forecast(split, {"hp": health(split)}, np.arange(n), np.eye(8)[sequence()[:n]])[0]["hp"]
        post = np.load(OUT / f"navvictim-{split}-local.npz")["ix"]
        assert not np.intersect1d(test, post).size
        base[post] = np.clip(base[post] + correction(d, h, split, post), 0, 1)
        p = {k: np.full(len(test), np.nan) for k in ("carrier", "position")}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.isin(ix, tr)
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not np.intersect1d(tr, te).size
            for key in p:
                model = LogisticRegression(C=0.25, max_iter=500).fit(x[key][a], y[ix[a]])
                p[key][b] = model.predict_proba(x[key][b])[:, 1]
        expected = ref[
            (ref.split == split) & (ref.task == "winner") & (ref.model == "position") & (ref.control == "carrier")
        ]
        raw = (p["carrier"] - y[test]) ** 2 - (p["position"] - y[test]) ** 2
        np.testing.assert_allclose(weights(sub) @ raw, expected.gain.item(), atol=1e-10)
        pred = base.copy()
        pred[test] = np.clip(base[test] + 0.5 * (p["position"] - p["carrier"]), 0, 1)
        gain = (base - y[:n]) ** 2 - (pred - y[:n]) ** 2
        sec = sub.seconds.to_numpy()
        scopes = [
            ("all", np.arange(n)),
            ("eligible", test),
            ("first", test[first]),
            ("later", test[~first]),
            ("early", test[sec < 60]),
            ("middle", test[(sec >= 60) & (sec < 90)]),
            ("late", test[sec >= 90]),
            ("very_late", test[sec >= 100]),
        ]
        for scope, idx in scopes:
            f = dev.iloc[idx]
            for name in ["all", *sorted(f["map"].unique())]:
                j = idx if name == "all" else idx[f["map"].eq(name).to_numpy()]
                if not len(j):
                    continue
                frame = dev.iloc[j].reset_index(drop=True)
                w = weights(frame)
                by = pd.Series(w * gain[j]).groupby(frame.series).sum()
                draws = np.random.default_rng(1616).choice(by.to_numpy(), (5000, len(by))).sum(1)
                lo, hi = np.quantile(draws, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        map=name,
                        windows=len(j),
                        rounds=frame.groupby(keys).ngroups,
                        series=len(by),
                        positive=(by > 0).sum(),
                        base=w @ ((base[j] - y[j]) ** 2),
                        brier=w @ ((pred[j] - y[j]) ** 2),
                        gain=w @ gain[j],
                        lower=lo if len(by) > 1 else np.nan,
                        upper=hi if len(by) > 1 else np.nan,
                        observed=w @ y[j],
                        mean=w @ pred[j],
                        abs_shift=w @ abs(pred[j] - base[j]),
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "forkhold.csv", index=False)
    print(
        result[(result["map"] == "all") | ((result.scope == "eligible") & (result.split == "maps"))]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
