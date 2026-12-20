"""One-second carrier and lead teammate cue summaries for development plant calls.

Team starts with lead presence, distinct backup presence and sound coverage
(any player_sound seen in historical windows up to this cutoff in this demo).
Then for each second, newest first, carrier flags and T and CT player counts
for discharge, HP loss, potential enemy sight, enemy sight of player, step.
Events include players dying in that interval. Roles use cutoff survival.
Steps are emitted messages, not confirmed hearing. Sight is sampled at 2 Hz.
The wrong control uses the second closest living noncarrier or retains a sole
candidate. A missing lead gets zero flags for all three designs.
"""

import numpy as np
from history16 import OUT


def signals(d, h, ix, order):
    ix = np.asarray(ix)
    n = len(ix)
    r = np.arange(n)
    assert len(d) == len(h) and order.shape == (n, 2)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    c = inv.argmax(1)
    hp = h[ix, -5:, :, 5]
    pool = hp[:, -1, :5] > 0
    assert (inv.sum(1) == 1).all() and pool[r, c].all()
    pool[r, c] = False
    present = pool.any(1)
    backup = pool.sum(1) > 1
    near = np.load(OUT / "forkpath-local.npz")["dist"][ix, order[:, 0], -1, :5, 0]
    assert np.isfinite(near[pool]).all()
    rank = np.where(pool, near, np.inf).argsort(1, kind="stable")
    lead = rank[:, 0]
    alt = np.where(backup, rank[:, 1], lead)
    assert ((pool[r, lead] & pool[r, alt]) == present).all()
    assert ((lead != alt) == backup).all()

    xyz = h[ix, -1, :5, :3]
    nearest = np.where(pool, np.linalg.norm(xyz - xyz[r, c, None], axis=2), np.inf).argmin(1)
    sound = np.load(OUT / "demosound-local.npz")["events"][..., 0]
    assert len(sound) == len(d)
    timeline = d[["series", "demo", "round", "seconds"]].reset_index(drop=True)
    timeline["seen"] = sound.any((1, 2, 3))
    seq = timeline.sort_values(["series", "demo", "round", "seconds"])
    covered = seq.groupby(["series", "demo"]).seen.cummax().sort_index().to_numpy()[ix]
    steps = sound[ix, -4:, :, 1]
    shots = np.load(OUT / "fireclock-local.npz")["counts"][ix]
    sight = np.load(OUT / "pastview-local.npz")["possible"][ix, -4:]
    is_t = np.arange(10) < 5
    sight &= is_t[:, None] != is_t[None, :]
    assert steps.shape == shots.shape == (n, 4, 10)
    common = [present, backup, covered]
    flags = []
    for k in (2, 0):
        bins = slice(k, k + 2)
        links = sight[:, bins].any(1)
        v = np.stack(
            [shots[:, bins].any(1), hp[:, k] > hp[:, k + 2], links.any(2), links.any(1), steps[:, bins].any(1)], axis=2
        )
        common.extend([v[r, c], v[:, :5].sum(1), v[:, 5:].sum(1)])
        flags.append(v)
    team = np.column_stack(common).astype(float)

    def add(slot, offset):
        return np.c_[team, flags[offset][r, slot] & present[:, None]]

    out = dict(
        nearest=add(nearest, 0),
        own=team[:, np.r_[0:8, 18:23]],
        own_step=team[:, [0, 1, 2, 7, 22]],
        no_step=np.delete(team, [7, 12, 17, 22, 27, 32], axis=1),
        team=team,
        actual=add(lead, 0),
        wrong=add(alt, 0),
        lag=add(lead, 1),
    )
    assert all(np.isfinite(x).all() for x in out.values())
    return out


if __name__ == "__main__":
    from history16 import development, load_forecasts
    from plantcall16 import features

    d, h, _, _ = development()
    ix, order, x = features(d, h)
    z = signals(d, h, ix, order)
    scored = ix < len(load_forecasts()[0])
    assert scored.sum() == 5831
    np.testing.assert_array_equal(z["team"][:, 0], x["state"][:, 10] > 1)
    np.testing.assert_array_equal(z["team"][:, 1], x["state"][:, 10] > 2)
    a = z["actual"]
    b = z["wrong"]
    assert (a[z["team"][:, 1] == 0] == b[z["team"][:, 1] == 0]).all()
    print({key: v.shape for key, v in z.items()})
    print("scored lead, alternative, sound coverage", z["team"][scored, :3].sum(0))
    print("changed vs wrong, lag", [(a[scored] != z[key][scored]).any(1).sum() for key in ("wrong", "lag")])
