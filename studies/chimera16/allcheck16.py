"""Audit all-hit extraction against old sampled development injuries.

Compare exact lag/freshness on old living helper slots, separately measure
eligibility changes from replacing 8 Hz poses with tick -1. Pose comparisons
use only exactly coincident sample ticks, for live slots in the old cache.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def audit(z):
    d = load_forecasts()[0]
    n = len(d)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    old = np.load(OUT / "retaliate-local.npz")
    ev = old["event"][:n]
    r, j = np.where((ev[..., 0] > 0) & (ev[..., 5] == 0))
    age, i = ev[r, j, :2].T
    tick = d.seconds.to_numpy()[r] * 64 - age
    t = 15 - age // 8
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    slots = np.arange(10)
    team = (j[:, None] // 5 == slots // 5) & (j[:, None] != slots)
    pool = team & (fine[r, t, :, 5] > 0)
    ans = old["answer"][r, j]
    race = old["race"][r, j]
    reply = np.where(ans[:, :, 1] > 0, ans[:, :, 1], 33)
    incoming = np.where(race[:, :, 1] > 0, race[:, :, 1], 33)
    fresh = ~(ans[:, :, 3:].any(2) | race[:, :, 2:4].any(2))

    def outcomes(live, clean, a, b):
        group = (live.sum(1) >= 2) & (clean | ~live).all(1)
        win = np.where(live, a, 33).min(1) < np.where(live, b, 33).min(1)
        return group, win & group

    group, win = outcomes(pool, fresh, reply, incoming)
    assert group[r < n].sum() == 1049 and win[r < n].sum() == 45
    keys = pd.MultiIndex.from_arrays([rd[r], tick, j])
    q = z["r"]
    assert ((q >= 0) & (q < len(d))).all()
    allkeys = pd.MultiIndex.from_arrays([rd[q], z["tick"], z["j"]])
    assert keys.is_unique and allkeys.is_unique
    np.testing.assert_array_equal(z["sampled"], allkeys.isin(keys))
    ix = allkeys.get_indexer(keys)
    found = ix >= 0
    u = ix.clip(min=0)
    src = z["i"][u]
    a, b, c = [z[key][u] for key in ("reply", "incoming", "fresh")]
    assert a.shape == b.shape == c.shape == pool.shape and c.dtype == bool
    pose = z["pose"][u]
    assert pose.shape == (len(u), 2, 10, 6)
    now = team & (pose[:, 0, :, 5] > 0)
    new_group, new_win = outcomes(now, c, a, b)
    exact = found & ((16 - t) * 8 - age == 1)
    errors = []
    for offset in [0, 1]:
        prev = fine[r, t - 2 * offset]
        diff = ~np.isclose(prev, pose[:, offset], rtol=0, atol=0.01).all(2)
        errors.append(((prev[:, :, 5] > 0) & diff).any(1) & exact)
    rows = []
    for name, m in dict(scored=r < n, scored_fresh=(r < n) & group, scored_hits=(r < n) & win).items():
        f = m & found
        live = f[:, None] & pool
        rows.append(
            dict(
                subset=name,
                old=m.sum(),
                matched=f.sum(),
                missing=(m & ~found).sum(),
                shooter_diff=(f & (src != i)).sum(),
                slots=live.sum(),
                reply_diff=(live & (a != reply)).sum(),
                incoming_diff=(live & (b != incoming)).sum(),
                fresh_diff=(live & (fresh != c)).sum(),
                pose_events=(m & exact).sum(),
                pose1_diff=(m & errors[0]).sum(),
                pose17_diff=(m & errors[1]).sum(),
                helper_set_change=(f & (pool != now).any(1)).sum(),
                eligible_change=(f & (group != new_group)).sum(),
                positive_change=(f & (win != new_win)).sum(),
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = audit(np.load(OUT / "allhit-local.npz"))
    print(out.to_string(index=False))
    out.to_csv(OUT / "allcheck.csv", index=False)
    assert not out[["missing", "shooter_diff", "reply_diff", "incoming_diff", "fresh_diff"]].to_numpy().any()
