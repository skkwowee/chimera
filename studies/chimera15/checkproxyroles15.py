"""Estimate how auxiliary supervision changes gains from teammate assignment."""

import numpy as np
import pandas as pd
from integrate15 import offset
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def main():
    from features14 import development

    d, y, m = load_forecasts()
    f, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(y)])
    t = targets(f, h, r)[0][: len(y), :, 1]
    change = np.isin(y, [0, 2])
    ten = change & (h[: len(y), -1, :, 5] > 0).all(1) & (t > 0).any(1)
    assert ten.sum() == 658 and change.sum() == 2450

    def read(name):
        a = np.load(DEST / f"{name}.npy")
        assert a.shape == (6, len(y)) and ((a >= 0) & (a <= 1)).all()
        return a

    np.testing.assert_allclose(read("proxyroles-off"), read("rotation-off-0"), rtol=0, atol=1e-6)
    plain = ["rotation-off-0", "rotation-state-0", *(f"rotation-combined-{i}" for i in range(5))]
    proxy = ["proxyroles-sign", "proxyroles-state", *(f"proxyroles-pair{i}" for i in range(5))]
    raw = np.array([[read(name) for name in group] for group in (plain, proxy)])
    rows = []
    for block, s in [("first", slice(3)), ("second", slice(3, 6)), ("six", slice(6))]:
        p = offset(0.75 * m["candidate"]["direction"][:, 1].astype(float) + 0.25 * raw[:, :, s].mean(2), 0.15)
        for group, mask in [("ten", ten), ("all", change)]:
            w = weights(d[mask])
            e = (p[..., mask] - (y[mask] == 2)) ** 2

            def report(test, base, new, w=w, mask=mask, block=block, group=group):
                by = pd.Series(w * (base - new)).groupby(d.series.to_numpy()[mask]).sum().to_numpy()
                assert len(by) == 16
                lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        block=block,
                        group=group,
                        test=test,
                        windows=mask.sum(),
                        reference=w @ base,
                        estimate=w @ new,
                        gain=by.sum(),
                        lower=lo,
                        upper=hi,
                        improved=(by > 0).sum(),
                    )
                )

            errors = np.concatenate([e[:, :3], e[:, 3:].mean(1, keepdims=True)], axis=1)
            for name, (original, state, pair, rot) in zip(("plain", "proxy"), errors, strict=True):
                report(name + "_assignment", rot, pair)
                report(name + "_vs_state", state, pair)
                report(name + "_vs_original", original, pair)
            for i, key in enumerate(("original", "state", "pair", "rotated")):
                report("add_proxy_" + key, errors[0, i], errors[1, i])
            report("interaction", errors[0, 2] - errors[0, 3], errors[1, 2] - errors[1, 3])
    table = pd.DataFrame(rows)
    ref = pd.read_csv(DEST / "rotation_comparison.csv").query("recipe=='combined' and control=='reassigned'")
    for col in ("gain", "lower", "upper"):
        np.testing.assert_allclose(table.query("test=='plain_assignment'")[col], ref[col], rtol=0, atol=1e-9)
    print(table.query("block=='six' and group=='ten'").round(6).to_string(index=False))
    table.to_csv(DEST / "proxyroles_comparison.csv", index=False)


if __name__ == "__main__":
    main()
