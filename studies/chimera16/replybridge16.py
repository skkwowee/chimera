"""Where does improved prediction of the first duel stop helping round forecasts?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights
from replyedge16 import labels


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    first = labels(h[:, -1, :, 5] > 0)[0][:n]
    y = dev.win.to_numpy()
    np.testing.assert_array_equal(y, d.win.to_numpy()[:n])
    phase = h[:n, -1, 0, 13] > 0
    active = ~first[:, -1]
    count = (h[:n, -1, :, 5] > 0).reshape(n, 2, 5).sum(2)
    neutral = count[:, 0] == count[:, 1]

    def sides(p):
        return np.c_[p[:, -1], p[:, :25].sum(1), p[:, 25:50].sum(1)]

    rows = []
    audit = []
    for split in ("teams", "maps"):
        q = np.load(OUT / f"replyduel-{split}-local.npz")
        v = q["value"]
        base = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        truth = sides(first)

        def expectation(p, v=v):
            return (p * v).sum(1)

        oracle = expectation(truth)
        risk = 1 - q["edge"][:, -1]
        all_rows = np.ones(n, bool)
        for key in ("edge", "equipment", "peer"):
            old, new = sides(q[key]), sides(q["duel"])
            a, b = expectation(old), expectation(new)
            change = b - a
            projected = (a - oracle) ** 2 - (b - oracle) ** 2
            residual = 2 * change * (y - oracle)
            standalone = (a - y) ** 2 - (b - y) ** 2
            absorbed = 2 * change * (base - a)
            gain = (base - y) ** 2 - (base + change - y) ** 2
            np.testing.assert_allclose(standalone, projected + residual, atol=1e-12)
            np.testing.assert_allclose(gain, standalone - absorbed, atol=1e-12)
            slices = dict(all=all_rows)
            if key == "edge":
                slices.update(
                    pre=~phase,
                    post=phase,
                    even=neutral,
                    uneven=~neutral,
                    high=risk >= 0.5,
                    low=risk < 0.5,
                    observed=active,
                    absent=~active,
                )
            for label, m in slices.items():
                w = weights(dev.iloc[m])

                def avg(x, w=w, m=m):
                    return w @ x[m]

                audit.append(
                    dict(
                        split=split,
                        control=key,
                        scope=label,
                        windows=m.sum(),
                        mean_abs_shift=avg(abs(change)),
                        projected_gain=avg(projected),
                        outcome_residual=avg(residual),
                        standalone_gain=avg(standalone),
                        overlap=avg(absorbed),
                        unclipped_gain=avg(gain),
                        linear=avg(2 * change * (y - base)),
                        penalty=avg(change**2),
                    )
                )
            w = weights(dev)
            for task, u, z, t in [
                ("side", old, new, truth),
                ("projected", a, b, oracle),
                ("standalone", a, b, y),
                ("route_half", base, np.clip(base + 0.5 * change, 0, 1), y),
                ("route_full", base, np.clip(base + change, 0, 1), y),
            ]:
                l = (u - t) ** 2
                r = (z - t) ** 2
                if l.ndim == 2:
                    l, r = l.sum(1), r.sum(1)
                rows.append(
                    dict(
                        split=split,
                        control=key,
                        task=task,
                        reference=w @ l,
                        loss=w @ r,
                        ece=score(z, t, w)["ece"] if t is y else np.nan,
                        **interval(dev, w, l - r),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "replybridge.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "replyoverlap.csv", index=False)


if __name__ == "__main__":
    main()
