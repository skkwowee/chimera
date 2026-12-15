"""Compare matched six-seed losses, averaging losses across four assignment controls."""

import sys

import numpy as np
import pandas as pd
import torch
from candidate15 import construct
from integrate15 import offset
from rotations15 import KINDS, make
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def check():
    torch.manual_seed(121)
    x = torch.randn(6, 17, 10, 76)
    v = torch.ones(6, 10, dtype=torch.bool)
    v[0, 2] = False
    for kind in KINDS:
        actual = make(x, v, kind, 0)
        torch.testing.assert_close(actual[0], x[0])
        if kind == "combined":
            assert not actual[1:, ..., 15:19].any()
        for k in range(1, 5):
            z = make(x, v, kind, k)
            torch.testing.assert_close(z[0], x[0])
            torch.testing.assert_close(z.reshape(6, 17, 2, 5, 76).sum(3), actual.reshape(6, 17, 2, 5, 76).sum(3))
            assert not torch.equal(z, actual)
    print("All rotation views verified")


def main():
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(y)])
    t = targets(frame, h, r)[0][: len(y), :, 1]
    change = np.isin(y, [0, 2])
    ten = change & (h[: len(y), -1, :, 5] > 0).all(1) & (t > 0).any(1)
    assert ten.sum() == 658 and change.sum() == 2450
    prior = m["candidate"]
    current = construct(prior)["both"]
    fixed = current[:, 2] / current[:, [0, 2]].sum(1)

    def read(kind, i):
        q = np.load(DEST / f"rotation-{kind}-{i}.npy")
        assert q.shape == (6, len(y)) and ((q >= 0) & (q <= 1)).all()
        return q

    preds = {k: np.stack([read(k, i) for i in range(5 if k in KINDS else 1)]) for k in ("off", "state", *KINDS)}
    rows = []
    for block, s in [("first", slice(3)), ("second", slice(3, 6)), ("six", slice(6))]:
        for group, mask in [("ten", ten), ("all", change)]:
            w = weights(d[mask])
            truth = (y[mask] == 2).astype(float)
            loss = {}
            for k, p in preds.items():
                blended = offset(
                    0.75 * prior["direction"][mask, 1].astype(float) + 0.25 * p[:, s].mean(1)[:, mask], 0.15
                )
                loss[k] = (blended - truth) ** 2
            for k in KINDS:
                error = loss[k][0]
                controls = {
                    "reassigned": loss[k][1:].mean(0),
                    "state": loss["state"][0],
                    "off": loss["off"][0],
                    "current": (fixed[mask] - truth) ** 2,
                }
                for key, base in controls.items():
                    by = pd.Series(w * (base - error)).groupby(d.series.to_numpy()[mask]).sum().to_numpy()
                    assert len(by) == 16
                    interval = np.random.default_rng(1515).choice(by, (20000, 16)).sum(1)
                    lo, hi = np.quantile(interval, [0.025, 0.975])
                    rows.append(
                        dict(
                            block=block,
                            group=group,
                            recipe=k,
                            control=key,
                            windows=mask.sum(),
                            baseline=w @ base,
                            brier=w @ error,
                            gain=by.sum(),
                            lower=lo,
                            upper=hi,
                            improved=(by > 0).sum(),
                            rotations_beaten=((loss[k][1:] @ w) > (w @ error)).sum(),
                        )
                    )
    table = pd.DataFrame(rows)
    print(table.query("block=='six' and group=='ten'").round(6).to_string(index=False))
    table.to_csv(DEST / "rotation_comparison.csv", index=False)


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        main()
