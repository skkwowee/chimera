"""Nectar. Check timing probabilities and independently replay all labels."""

import numpy as np
import torch
from nectarnet16 import OUT, load, targets
from nectarrisk16 import Risk


class Probe(Risk):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.exit = torch.randn(3, 2, 10, dtype=torch.float64)
        self.delay = torch.randn(3, 1, 1, 5, 2, dtype=torch.float64) * 0.4


def clock_check():
    torch.manual_seed(19)
    net = Probe()
    clock = torch.randn(3, 4, 10, 6, dtype=torch.float64)
    state = torch.randn(3, 40, 2, dtype=torch.float64)
    for key in ("risk", "hazard"):
        net.key = key
        q, trail = net.timing(clock, state)
        for fold, row, player in np.ndindex(3, 4, 10):
            shot = np.zeros(6)
            none = np.zeros(11)
            live = 1.0
            for b in range(5):
                loc = state[fold, row * 10 + player].numpy()
                odds = loc @ net.exit[fold].numpy()[:, b * 2 : b * 2 + 2] + net.delay[fold, 0, 0, b].numpy() * 5 - 4.0
                other = np.exp(odds) * (key == "risk")
                risk = np.exp(float(clock[fold, row, player, b]))
                stay = live / (1 + risk + other.sum())
                shot[b] = risk * stay
                none[[b, b + 5]] = other * stay
                live = stay
            none[-1] = live
            shot[-1] = none.sum()
            np.testing.assert_allclose(q[fold, row, player].exp().numpy(), shot, atol=1.0e-12)
            np.testing.assert_allclose(trail[fold, row, player].exp().numpy(), none / none.sum(), atol=1.0e-12)
        print("enumeration", key, flush=True)


def main():
    clock_check()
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
            damage = later & hit & (x == actor)
            y = 155
            if len(shots):
                first = shots.min()
                assert t["first"][b, actor] == first
                phase = sum(first >= cut for cut in (16, 32, 64, 128))
                label = 30
                if damage.any():
                    moment = tick[damage].min()
                    names = set(k[damage & (tick == moment)])
                    if len(names) == 1:
                        victim = next(iter(names))
                        if moment < at + first:
                            mismatch += 1
                            assert not use
                            print("ordering exception", b, actor, moment - at, first, flush=True)
                        own = later & lethal & (k == victim)
                        role = 2 if (own & (x == actor)).any() else int(own.any())
                        dead = (later & (kind == 1) & (k == actor)).any()
                        label = (victim % 5) * 6 + role * 2 + int(dead)
                y = phase * 31 + label
            assert y == t["code"][b, actor]
    print("checked", n, quiet, mismatch)


if __name__ == "__main__":
    main()
