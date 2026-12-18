"""Descriptive development-only sight transitions of quiet helpers.

Each observation is an untied victim-window from hitreply16. Freeze the set
of live allies (>=2) at the final snapshot strictly before impact, 1..32 ticks
before it. Quiet excludes any of those allies firing or hitting the shooter in
the prior 32 ticks. Strict also excludes impact-tick fire or damage by those
allies. Compare potential sight at snapshots 32 or 64 ticks apart. Gain and
loss require exactly one sightline at one endpoint and none at the other.
Sight is sampled geometry, not verified perception or a continuous trajectory.
Rows overlap and observations may cluster by round.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development


def main():
    d, h, _, _ = development()
    with np.load(OUT / "retaliate-local.npz") as cache:
        e = cache["event"]
        assert len(e) == len(d)
        r, j = np.where((e[..., 0] > 0) & (e[..., 5] == 0))
        a = cache["answer"][r, j]
    age, i, _, hp, _, _ = e[r, j].T
    k = 15 - age // 32
    assert ((age >= 33) & (age <= 96) & (i // 5 != j // 5) & ((16 - k) * 32 > age)).all()
    slot = np.arange(10)
    live = (h[r, k, :, 5] > 0) & (slot // 5 == j[:, None] // 5) & (slot != j[:, None])
    n = live.sum(1)
    quiet = (n >= 2) & ~(live & ((a[:, :, 3] > 0) | (a[:, :, 4] > 0))).any(1)
    strict = quiet & ~(live & ((a[:, :, 6] > 0) | (a[:, :, 7] > 0))).any(1)
    with np.load(OUT / "pastview-local.npz") as cache:
        view = cache["possible"]
        assert view.shape[1] == 9 and k.min() - 10 >= 0
        now = view[r, k - 8, :, i] & live
    reply = live & (a[:, :, 1] > 0)
    assert (a[:, :, 1] <= 32).all()
    out = []
    for lag in [32, 64]:
        old = view[r, k - 8 - lag // 32, :, i] & live
        same = (now & old).any(1)
        u = now.sum(1)
        v = old.sum(1)
        groups = {
            "one_now": (u == 1, now),
            "one_before": (v == 1, old),
            "gain": ((u == 1) & (v == 0), now),
            "loss": ((u == 0) & (v == 1), old),
            "held": ((u == 1) & (v == 1) & same, now),
            "switched_now": ((u == 1) & (v == 1) & ~same, now),
            "switched_before": ((u == 1) & (v == 1) & ~same, old),
            "neither": ((u == 0) & (v == 0), now),
        }
        if lag == 64:
            middle = view[r, k - 9, :, i] & live
            groups["gain_from_both"] = ((u == 1) & (v == 0) & ~middle.any(1), now)
        for sample, mask in [("quiet", quiet), ("strict", strict)]:
            for name, (group, focal) in groups.items():
                m = mask & group
                who = focal & reply
                out.append(
                    dict(
                        sample=sample,
                        lag_ticks=lag,
                        transition=name,
                        events=m.sum(),
                        lethal=(m & (hp == 0)).sum(),
                        any_reply=reply[m].any(1).sum(),
                        focal_fire=(focal[m] & (a[m, :, 0] > 0)).any(1).sum(),
                        focal_reply=who[m].any(1).sum(),
                        focal_fire_after6_and_reply=(who[m] & (a[m, :, 0] > 6)).any(1).sum(),
                        uniform_hits=(reply[m].sum(1) * focal[m].sum(1) / n[m]).sum(),
                    )
                )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "helperchange.csv", index=False, float_format="%.6f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
