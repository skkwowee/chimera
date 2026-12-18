"""Stress-test the frozen half-difference correction on postplant subgroups."""

import numpy as np
import pandas as pd
from retakeintent16 import (
    OUT,
    LogisticRegression,
    design,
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
    ix, x = design(h, True)
    test = ix[ix < n]
    assert len(test) == 1671
    frame = dev.iloc[test].reset_index(drop=True)
    first = frame.seconds == frame.groupby(["series", "demo", "round"]).seconds.transform("min")
    assert first.sum() == frame.groupby(["series", "demo", "round"]).ngroups
    nav = np.load(OUT / "retakeprogress-local.npz")
    loc = np.searchsorted(nav["ix"], test)
    np.testing.assert_array_equal(nav["ix"][loc], test)
    live = h[test, -1, 5:, 5] > 0
    trusted = (nav["trusted"][loc, -1] | ~live).all(1)
    kit = (np.load(OUT / "kits-local.npy")[test, -1, 5:].astype(bool) & live).any(1)
    ref = pd.read_csv(OUT / "retakebroad.csv")
    rows = []
    y = frame.win.to_numpy()
    for split in ("teams", "maps"):
        base = forecast(split, {"hp": health(split)}, np.arange(n), np.eye(8)[sequence()[:n]])[0]["hp"][test]
        prob = {k: np.full(n, np.nan) for k in ("state", "team")}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(ix, tr), np.isin(ix, te)
            if not b.any():
                continue
            assert not np.intersect1d(tr, te).size
            for key in prob:
                model = LogisticRegression(C=0.5, max_iter=500).fit(x[key][a], d.win.to_numpy()[ix[a]])
                prob[key][ix[b]] = model.predict_proba(x[key][b])[:, 1]
        pred = np.clip(base + 0.5 * (prob["state"][test] - prob["team"][test]), 0, 1)
        assert np.isfinite(pred).all()
        diff = (base - y) ** 2 - (pred - y) ** 2
        expected = ref[
            (ref.split == split) & (ref.scope == "post") & (ref.control == "hp") & (ref.model == "delta_state")
        ]
        np.testing.assert_allclose(weights(frame) @ diff, expected.gain.item(), atol=1e-10)
        for phase, subset in [
            ("all", np.ones(len(frame), bool)),
            ("first", first.to_numpy()),
            ("later", ~first.to_numpy()),
        ]:
            for group, mask in [
                ("all", live.any(1)),
                ("trusted", trusted),
                ("fallback", ~trusted),
                ("kit", kit),
                ("no_kit", ~kit),
            ] + [(name, frame["map"].eq(name).to_numpy()) for name in sorted(frame["map"].unique())]:
                use = subset & mask
                if not use.any():
                    continue
                sub = frame[use].reset_index(drop=True)
                w = weights(sub)
                by = pd.Series(w * diff[use]).groupby(sub.series).sum()
                rng = np.random.default_rng(1616)
                boot = rng.choice(by.to_numpy(), (5000, len(by))).sum(1)
                low, high = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=phase,
                        group=group,
                        windows=len(sub),
                        rounds=sub.groupby(["series", "demo", "round"]).ngroups,
                        series=len(by),
                        positive=(by > 0).sum(),
                        base=w @ ((base[use] - y[use]) ** 2),
                        brier=w @ ((pred[use] - y[use]) ** 2),
                        gain=w @ diff[use],
                        lower=low if len(by) > 1 else np.nan,
                        upper=high if len(by) > 1 else np.nan,
                        observed=w @ y[use],
                        mean=w @ pred[use],
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "routehold.csv", index=False)
    print(result[(result.scope == "first") | (result.group == "all")].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
