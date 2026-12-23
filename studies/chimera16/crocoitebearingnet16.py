"""Add relational evidence only for living players off current lines.
Observer movement uses the current opponent position as a fixed reference.
All-enemy locations are available only in spectator review."""

import numpy as np
from crocoitebearingcache16 import FILE as CACHE
from crocoitecostnet16 import rotate
from crocoitefeedten16 import degrees, events
from crocoiteforkset16 import ROOT, development, features, fit, g, labels, matrices, sample, torch

FILE = ROOT / "crocoitebearingnet-board-local.npz"


def relations(z, s):
    x = z["x"][s, 4]
    pre = z["x"][s, 1]
    live = x[:, :, 5] > 0
    screen = live & ~z["view"][s, 3].any(2)
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(s, f["s"])
        direct, route = f["direct"], f["route"]
    slot = np.arange(10)
    team = slot[:, None] // 5 == slot // 5
    other = live[:, None, :] & ~team
    ally = live[:, None, :] & team & ~np.eye(10, dtype=bool)
    donor = rotate(live)
    i = np.arange(len(s))[:, None]

    def proximity(dist, mask):
        v = np.exp(-dist / 600) * mask
        return np.stack([v.max(2), v.sum(2), (v**2).sum(2), ((dist < 450) & mask).sum(2)], 2)

    def space(dist):
        return np.concatenate([proximity(dist, other), proximity(dist, ally)], 2)

    gap = x[:, None, :, :3] - x[:, :, None, :3]
    direction = gap / direct[:, :, :, None].clip(1)
    delta = x[:, :, :3] - pre[:, :, :3]
    theta = degrees(x)
    before = x.copy()
    before[:, :, 3:5] = pre[:, :, 3:5]
    change = degrees(before) - theta
    donor_turn = change[i, donor]

    def motion(d, turn):
        along = (direction * d[:, :, None, :]).sum(3)
        incoming = along + along.transpose(0, 2, 1)
        result = []
        for v in (along, incoming, turn, np.exp(-theta / 15) * (x[:, :, 14, None] <= 0)):
            u = v * other * np.exp(-direct / 600)
            result.extend([u.max(2), u.sum(2)])
        return np.stack(result, 2)

    linear = space(direct)
    nav = space(route)
    shift = motion(delta, change)
    fake = motion(delta[i, donor], donor_turn)
    clock = (100 * z["r"][s, None].astype(np.int64) + slot) * 10**7 + z["t"][s, None]
    count = events(z)

    def signals(donor, lo):
        cols = []
        for key in ("shot", "step", "give", "take"):
            cue = count(key, lo, lo + 16, clock)[i, donor]
            v = np.exp(-direct / 850) * other * cue[:, None, :]
            cols.extend([v.sum(2), (v * change).sum(2)])
        return np.stack(cols, 2)

    cue = signals(np.broadcast_to(slot, live.shape), -16)
    wrong = signals(donor, -16)

    def make(mode):
        base = linear.copy()
        base[:, :, :4] *= mode != "friends"
        base[:, :, 4:] *= mode != "enemy"
        base *= mode != "base"
        rich = mode in ("full", "wrong", "mute", "shuffle")
        out = np.concatenate(
            [
                base,
                nav * (rich or mode == "nav"),
                (fake if mode == "shuffle" else shift) * (rich or mode == "motion"),
                (wrong if mode == "wrong" else cue) * (rich and mode != "mute"),
            ],
            2,
        )
        return (out * screen[:, :, None]).astype("f")

    return make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = labels(z, 256)
    s = a["s"]
    mask, aux, design = matrices(z, a)
    x = features(z, s)("full").astype("f")
    player = design("full")
    rel = relations(z, s)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "base", "line", "enemy", "friends", "nav", "motion", "wrong", "mute", "shuffle"):
            if split != "strict" and mode in ("wrong", "shuffle", "friends", "motion"):
                continue
            v = np.concatenate([player, rel(mode)], 2)
            a[split + "_" + mode] = fit(x, a, tr[:, s], te[:, s], 368, "solo", mask, v, aux)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
