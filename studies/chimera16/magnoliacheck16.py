"""Magnolia. Replay all active outcomes with a second label implementation.
Independently index each death and its living opponents in the event
log. Compare simultaneous, late and missing reports and verify the
Backup projection on all held rows. No prediction uses replay labels.
"""

import numpy as np
from magnoliascore16 import OUT, load, read, targets
from magnoliasupport16 import pool, subtraction


def verify(z, v, truth):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    # One chronological index per development round.
    active = np.flatnonzero(z["active"])
    lo, hi = np.searchsorted(ev[:, 0], [z["r"][active], z["r"][active] + 1])
    tag, short, result = truth
    counts = np.zeros(4, int)
    for i, l, h in zip(active, lo, hi, strict=True):
        ticks = ev[l:h, 1] - z["tick"][i]
        events = ev[l:h][(ticks >= 1) & (ticks <= 128)]
        t, x, k, w, kind, hp = events[:, 1:].T
        t = t - z["tick"][i]
        duel = (x >= 0) & (k >= 0) & (w > 0) & (x // 5 != k // 5)
        kill = (kind == 1) & duel
        damage = (kind == 0) & (hp > 0) & duel
        shots = (kind == 2) & (w > 0)
        live = z["live"][i]
        for target in np.flatnonzero(live):
            counts[0] += 1
            when = z["lost"][i, target]
            people = np.unique(x[kill & (k == target) & (t == when)])
            if len(people) != 1:
                assert tag[i, target] == short[i, target] == 10
                assert not result[i, target].any()
                continue
            shooter = people[0]
            code = shooter % 5 + 5 * int(when > 64)
            assert tag[i, target] == code
            assert short[i, target] == (code if z["lost"][i, shooter] > 128 else 10)
            counts[1] += 1
            for other in np.flatnonzero(live & (np.arange(10) // 5 != target // 5)):
                before = t <= when
                pair = (x == target) & (k == other)
                shot = (shots & (x == other) & before).any()
                a = np.array(
                    [
                        z["lost"][i, other] > 128,
                        (damage & (k == target) & (x == other) & before).any(),
                        (damage & pair & before).any(),
                        shot,
                        (kill & pair & (t < when)).any(),
                    ]
                )
                assert np.array_equal(result[i, target, other % 5], a)
                assert shot == (v["shot"][i, other] <= when)
                if other == shooter:
                    assert a[1] and a[3] and not a[4]
                counts[2] += 1
                counts[3] += int(other != shooter and shot)
    print("verified", counts)


def main():
    z, v = load()
    truth = targets(z)
    verify(z, v, truth)
    i, p = read(z, "strict", "bound")
    h, slots, valid, y = pool(z, i, truth)
    a, b = subtraction(p, h, valid)
    assert (b <= a).all()
    r = np.arange(len(i))
    when = z["lost"][i, h]
    shot = v["shot"][i[:, None], slots]
    tag = truth[0][i, h]
    rep = (tag[:, None] < 10) & (tag[:, None] % 5 != np.arange(5)) & valid
    np.testing.assert_array_equal((shot <= when[:, None]) & rep, y[:, :, 2] > 0)
    cause = p["cause"][r, h].reshape(-1, 2, 5).sum(1)
    assert (b[:, :, 2] <= cause.sum(1, keepdims=True) - cause + 1.0e-6).all()
    print("backup", y.sum((0, 1)), len(i))


if __name__ == "__main__":
    main()
