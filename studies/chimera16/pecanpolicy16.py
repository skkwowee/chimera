"""Pecan. Matched actor decisions at regular pauses, strict development only.

At the first pause either model crosses its threshold, each names its
most likely player. Different restricts to disagreements. Own counts
missed rounds as no correct selection. Clean requires one second without
firing, opposing gun HP or death, followed by death by +5s. Score also
on delayed death alone. Prior alerts were designed for that easier
target. Intervals resample series at fixed forecasts and thresholds.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from irokobank16 import BANK
from merantibank16 import FILE
from osierbank16 import FILE as SENSOR
from rotateroute16 import bootstrap


def main():
    d = development()[0]
    with np.load(BANK) as f:
        r, g, clock, shot = (f[k] for k in ("r", "g", "clock", "when"))

    def read(src, k):
        with np.load(src) as f:
            np.testing.assert_array_equal(r, f["r"])
            return f[k]

    direct = read(OUT / "pecanscore-local.npz", "direct")
    full = read(OUT / "pecanscore-local.npz", "clean")
    both = read(OUT / "pecanprice-local.npz", "clean")
    delayed = read(OUT / "pecanscore-local.npz", "late")
    angle = read(OUT / "pecannet-strict-no_angle-local.npz", "pred")[..., 7:10].sum(2)
    mix = read(OUT / "osierprice-local.npz", "mix") - read(OUT / "osierprice-local.npz", "mix_early")
    lag = read(FILE, "lag")
    clean = np.minimum(shot, read(SENSOR, "hit").min(2)) > 64
    event = (lag > 64) & (lag <= 320)

    rows = []

    def compare(ref, method, base, model, threshold, cut):
        scores = (base, model)
        bids = np.stack([p.max(1) for p in scores])
        who = np.stack([p.argmax(1) for p in scores])
        calls = bids >= np.array([threshold, cut])[:, None]
        rounds = np.unique(g)

        def earliest(z):
            a = np.flatnonzero(z)
            return a[first(g[a], clock[a], -a)]

        def audit(name, ix, a, b):
            boot = bootstrap(d, r[ix])
            for key, target in (("late", event), ("clean", event & clean), ("early", lag <= 64)):

                def result(q, k, target=target):
                    out = np.zeros(len(ix), int)
                    out[np.searchsorted(g[ix], g[q])] = target[q, who[k, q]]
                    return out

                u, v = result(a, 0), result(b, 1)
                rows.append(
                    dict(
                        scope=name,
                        ref=ref,
                        model=method,
                        base_cut=threshold,
                        cut=cut,
                        task=key,
                        n=len(ix),
                        base_calls=len(a),
                        model_calls=len(b),
                        base_hits=u.sum(),
                        model_hits=v.sum(),
                        **boot(v - u),
                    )
                )

        all_rows = earliest(g >= 0)
        np.testing.assert_array_equal(g[all_rows], rounds)
        audit("own", all_rows, *[earliest(q) for q in calls])
        joint = earliest(calls.any(0))
        audit("common", joint, joint, joint)
        diff = joint[who[0, joint] != who[1, joint]]
        if len(diff):
            audit("different", diff, diff, diff)

    compare("direct", "full", direct, full, 0.25, 0.25)
    compare("no_angle", "full", angle, full, 0.25, 0.25)
    compare("blend", "full", mix, full, 0.35, 0.25)
    compare("blend", "delayed", mix, delayed, 0.35, 0.35)
    compare("full", "both", full, both, 0.25, 0.25)
    table = pd.DataFrame(rows)
    print(table.query("task=='clean' and scope=='common'").to_string(index=False))
    table.to_csv(OUT / "pecanpolicy.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
