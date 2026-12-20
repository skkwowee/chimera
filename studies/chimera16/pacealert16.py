"""One spectator alert per round on a specific live player's next-second pace.
Pick maximum surge score across all living players, tie by lower slot. Take
first threshold crossing before looking at future links or survival. Surge
is at least 60 more horizontal units traveled than during the prior second.
Calibration and precision conditional on an observed outcome.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts, windows
from paceall16 import outcomes
from value16 import future


def main(repaired=False):
    source = "paceprior" if repaired else "paceall"
    report = "pacealertprior" if repaired else "pacealert"
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"][:n] > 0)
    i, j = np.where(h[ix, -1, :, 5] > 0)
    r = ix[i]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    assert len(np.unique(rd)) == 518
    ok, y = outcomes(d, h, r, j)
    linked = future(windows(d, h)[0])[5][r] >= 0
    assert not (ok & ~linked).any()
    rows = []
    for split in ("maps", "teams"):
        cache = np.load(OUT / f"{source}-{split}-local.npz")
        np.testing.assert_array_equal(cache["r"], r)
        np.testing.assert_array_equal(cache["j"], j)
        for model in ("base", "fine", "total8"):
            p = cache[model][:, 0]
            assert ((p >= 0) & (p <= 1)).all()
            order = np.lexsort((j, -p, sec, rd))
            for threshold in (0.3, 0.4):
                eligible = order[p[order] >= threshold]
                call = eligible[np.unique(rd[eligible], return_index=True)[1]]
                a = call[ok[call]]
                assert len(a)
                pred = p[a]
                truth = y[a, 0]
                decile = np.minimum((10 * pred).astype(int), 9)
                ece = np.abs(np.bincount(decile, weights=pred - truth)).sum() / len(a)
                rows.append(
                    dict(
                        split=split,
                        model=model,
                        threshold=threshold,
                        rounds=len(np.unique(rd)),
                        calls=len(call),
                        t_calls=(j[call] < 5).sum(),
                        median_seconds=np.median(sec[call]),
                        missing=len(call) - len(a),
                        unlinked=(~linked[call]).sum(),
                        linked_dead=(linked[call] & ~ok[call]).sum(),
                        observed=len(a),
                        hits=truth.sum(),
                        false_positive=(~truth).sum(),
                        brakes=y[a, 1].sum(),
                        precision=truth.mean(),
                        forecast=pred.mean(),
                        bias=(pred - truth).mean(),
                        ece10=ece,
                        brier=((pred - truth) ** 2).mean(),
                        confirmed_per_call=truth.sum() / len(call),
                    )
                )
    out = pd.DataFrame(rows)
    assert (out.missing == out.unlinked + out.linked_dead).all()
    out.to_csv(OUT / f"{report}.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
