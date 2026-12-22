"""Orchid. Independently replay every development joint class."""

import numpy as np
from orchidnet16 import OUT, load, targets


def main():
    z, _ = load()
    t = targets(z)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    active = np.flatnonzero(z["active"])
    lo, hi = np.searchsorted(ev[:, 0], [z["r"][active], z["r"][active] + 1])
    n = quiet = mismatch = 0
    for b, l, r in zip(active, lo, hi, strict=True):
        at = z["tick"][b]
        events = ev[l:r]
        dt = events[:, 1] - at
        events = events[(dt > -32) & (dt <= 192)]
        _, tick, x, k, gun, kind, hp = events.T
        later = tick > at
        assert (tick <= at + z["remaining"][b]).all()
        fire = (gun > 0) & (kind == 2)
        duel = (gun > 0) & (x >= 0) & (k >= 0) & (x // 5 != k // 5)
        hit = duel & (kind == 0) & (hp > 0)
        lethal = duel & (kind == 1)
        for actor in np.flatnonzero(z["live"][b]):
            n += 1
            p = ~later & (((fire | hit) & (x == actor)) | (hit & (k == actor)))
            assert p.any() == t["prior"][b, actor].any()
            use = not p.any() and actor // 5 != z["i"][b] // 5
            quiet += int(use)
            shots = tick[later & fire & (x == actor)] - at
            damage = later & hit & ((x == actor) | (k == actor))
            y = 180
            if damage.any():
                start = tick[damage].min()
                index = damage & (tick == start)
                events_at = set(zip(x[index], k[index], strict=True))
                if len(events_at) == 1:
                    src, dst = next(iter(events_at))
                    foe = dst if src == actor else src
                    kind_id = 0 if src == actor else 1 + int((shots <= start - at).any())
                    kill = later & lethal
                    dead = (later & (kind == 1) & (k == actor)).any()
                    if (kill & (k == foe) & (x == actor)).any():
                        end = int(dead)
                    elif (kill & (k == actor) & (x == foe)).any():
                        end = 2
                    elif dead:
                        end = 3
                    elif (kill & (k == foe)).any():
                        end = 4
                    else:
                        end = 5
                    y = (foe % 5) * 36 + int(start - at >= 64) * 18 + kind_id * 6 + end
                    assert t["opening"][b, actor] == start - at
                else:
                    mismatch += 1
            assert y == t["code"][b, actor], (y, b, actor, t["code"][b, actor])
    print("checked, quiet, tied", n, quiet, mismatch)


if __name__ == "__main__":
    main()
