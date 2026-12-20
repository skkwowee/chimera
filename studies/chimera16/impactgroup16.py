"""Summarize helpers available just before an identified firearm impact.

Use only pre-impact poses, potential sight, and 1..32 tick prior events.
Fire can be toward any target. Prior hits distinguish the current shooter
from other enemies. Reassign all action history together within each set
of eligible helpers, keeping aim, support geometry and marginal totals fixed.
An injury with no helpers retains an all-zero row. With one helper the
control is identical. No feature uses the hit's severity or later replies.
"""

import numpy as np
from history16 import OUT
from impactkin16 import features as kinematics
from social16 import peer_index


def features(d, h, r, j, idx, k):
    """Take the first four outputs of impacthelper16.candidates after d,h."""
    r, j, idx, k = map(np.asarray, (r, j, idx, k))
    assert r.shape == j.shape and idx.shape == k.shape and r.ndim == idx.ndim == 1
    n = len(r)
    with np.load(OUT / "retaliate-local.npz") as cache:
        age, src = cache["event"][r, j, :2].T
        prior = cache["answer"][r[idx], j[idx], k, 3:6]
    z = kinematics(d, h, r[idx], j[idx], k, src[idx], age[idx])["fine"]
    # 6 visibility columns and 12 coarse pose columns precede fine pose.
    sight, incoming = z[:, 0], z[:, 1]
    near, assist, aim, back, stable = z[:, 19], z[:, 20], z[:, 22], z[:, 23], z[:, 29]
    fire, hit, other = (prior > 0).T
    fresh = np.where(fire, (33 - prior[:, 0]) / 32, 0)
    lookup = np.full((n, 10), -1)
    lookup[idx, k] = np.arange(len(idx))
    pool = lookup >= 0
    assert pool.sum() == len(idx)
    alt = lookup[idx, peer_index(pool)[idx, k]]
    np.testing.assert_array_equal(np.sort(alt), np.arange(len(idx)))
    np.testing.assert_array_equal(idx[alt], idx)

    def peak(*cols):
        out = np.zeros((n, len(cols)))
        np.maximum.at(out, idx, np.column_stack(cols))
        return out

    def count(*cols):
        out = np.zeros((n, len(cols)))
        np.add.at(out, idx, np.column_stack(cols))
        return out

    team = np.c_[
        pool.sum(1),
        count(sight, incoming, fire, hit, other),
        peak(near, assist, aim, back, stable, aim * sight, fresh),
        count(aim),
    ]

    def add(which):
        fired = fire[which]
        engaged = hit[which]
        return np.c_[
            team,
            peak(
                aim * fired,
                sight * fired,
                aim * engaged,
                sight * engaged,
                aim * fresh[which],
                back * fired,
                aim * sight * fired,
            ),
        ]

    out = dict(team=team, actual=add(slice(None)), wrong=add(alt))
    assert all(np.isfinite(v).all() and v.shape[1] <= 22 for v in out.values())
    return out


if __name__ == "__main__":
    from history16 import development, load_forecasts
    from impacthelper16 import candidates

    d, h, _, _ = development()
    r, j, idx, k, _, _, _, prior = candidates(d, h)
    z = features(d, h, r, j, idx, k)
    count = np.bincount(idx, minlength=len(r))
    np.testing.assert_array_equal(z["team"][:, 0], count)
    np.testing.assert_array_equal(z["team"][:, 3:6].sum(0), (prior > 0).sum(0))
    for v in z.values():
        assert not v[count == 0].any()
        np.testing.assert_array_equal(v[:, :14], z["team"])
    changed = (z["actual"] != z["wrong"]).any(1)
    assert not changed[count < 2].any()
    print({name: v.shape for name, v in z.items()})
    scored = r < len(load_forecasts()[0])
    print(
        "scored, no helper, multiple helpers, changed",
        scored.sum(),
        (scored & (count == 0)).sum(),
        (scored & (count > 1)).sum(),
        (scored & changed).sum(),
    )
