"""Directed candidate features at 250 and 500 ms. Future-free spectator coordinates."""

import numpy as np
from crocoiteeuclasequilldata16 import events
from crocoiteeuclasewakedata16 import follow, rotate
from crocoiteeuclasexylemnet16 import load, local, order, path
from crocoiteeuclasexylemnet16 import store as prev
from crocoiteeuclasezephyrnet16 import store

V = np.repeat(np.arange(10), 5)
G = (1 - V // 5) * 5 + np.tile(np.arange(5), 10)


def rev(p):
    return p.transpose(0, 2, 1)


def main():
    b, z, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    s = b["s"]
    live = b["alive"]
    i = np.arange(10)
    enemy = live[:, :, None] & live[:, None, :] & (i[:, None] // 5 != i // 5)
    mask = enemy[:, G, V]
    assert np.array_equal(mask, b["mask"].reshape(len(s), 50))
    victims, guns, t, ordered, tie = order(b)
    y = (victims[:, 0, None] == V) & (guns[:, 0, None] == G) & a["y"].any(1)[:, None]
    assert not y[~mask].any() and np.array_equal(y.reshape(-1, 10, 5).any(2), a["y"])
    out = dict(mask=mask, y=y)
    rot = rotate(live)
    row = np.arange(len(s))[:, None]
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    with np.load(local("data")) as f:
        bank = dict(f)
    for tick in (16, 32):
        prefix = str(tick) + "_"
        h = np.searchsorted(z["off"], tick)
        before, x = [z["x"][s, np.searchsorted(z["off"], u)] for u in (tick - 16, tick)]
        projected = x.copy()
        projected[:, :, :3] += x[:, :, :3] - before[:, :, :3]
        ray = z["view"][s, h - 1] & enemy
        smoke = z["veil"][s, h - 1] & enemy
        w = 1 - (bank[prefix + "remain"] / 2).clip(0, 1)
        near = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) / 850) * enemy
        now = follow(x, x, x[:, :, 3:5]) * w[:, :, None]
        old = follow(x, x, before[:, :, 3:5]) * w[:, :, None]
        ahead = follow(x, projected, x[:, :, 3:5]) * w[:, :, None]
        fake = follow(x, projected, x[row, rot, 3:5]) * w[:, :, None]
        speed = (np.linalg.norm(x[:, :, :3] - before[:, :, :3], axis=2) / 64).clip(0, 1.5)
        basic = np.dstack([a[prefix + "base"][:, :, [1, 2, 3, 4, 5, 7, 11, 12, 14, 16, 17]], w, speed])
        out[prefix + "slots"] = np.dstack([basic[:, V], basic[:, G]]).astype("f")

        def pair(*arrays):
            return np.stack([p[:, G, V] for p in arrays], 2).astype("f")

        out[prefix + "range"] = pair(near, near**2, ray, rev(ray), smoke, rev(smoke))
        for tag, aim in (("aim", now), ("old", old), ("lead", ahead), ("wrong", fake)):
            strike = aim * (ray + near * 0.6)
            out[prefix + tag] = pair(aim, rev(aim), aim * rev(aim), strike, rev(strike), strike * rev(strike))
            q = strike[:, G, V]
            back = strike[:, V, G]
            # Other opponents who could target the proposed attacker or victim.
            cover = strike.sum(1)[:, G] - back
            support = strike.sum(1)[:, V] - q
            other = strike.sum(2)[:, G] - q
            out[prefix + tag + "help"] = np.stack([cover, support, other, cover * q, support * back], 2).astype("f")
        for tag, end in (("cue", tick), ("stale", tick - 16), ("shuffle", tick)):
            cols = []
            for name in ("step", "shot", "give", "take"):
                e = count(name, end - 16, end) > 0
                if tag == "shuffle":
                    e = e[row, rot]
                cols.extend([e[:, G], e[:, V], e[:, V] * ahead[:, G, V], e[:, G] * ahead[:, V, G]])
            out[prefix + tag] = np.stack(cols, 2).astype("f")
        m = np.searchsorted(z["off"], tick - 16) - 1
        clear = z["view"][s, m] & enemy
        blocked = z["veil"][s, m] & enemy
        prior = bank[str(tick - 16) + "_remain"]
        again = bank[prefix + "age"] < 16
        expire = (prior > 0) & (prior <= 0.25) & ~again
        stay = (prior > 0.25) & ~again
        turn = (follow(x, before, x[:, :, 3:5]) - follow(x, before, before[:, :, 3:5])).clip(0)
        trade = (ray * now).sum(1)[:, G] - (ray * now)[:, V, G]
        protection = (ray * now).sum(1)[:, V] - (ray * now)[:, G, V]
        opened = blocked & ray
        held = blocked & smoke
        corner = ~(blocked | clear) & ray
        closing = (
            np.linalg.norm(before[:, :, None, :3] - before[:, None, :, :3], axis=3)
            - np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
        ) / 64

        def both(*xs):
            return np.stack([v[:, j, k] for v in xs for j, k in ((G, V), (V, G))], 2).astype("f")

        out[prefix + "utility"] = both(opened, held, corner, clear & smoke, clear & ray)
        out[prefix + "motion"] = both(turn * near, near * closing.clip(0, 2), near * (-closing).clip(0, 2))
        out[prefix + "cover"] = np.stack(
            [trade, protection, trade * now[:, G, V], protection * now[:, V, G]], 2
        ).astype("f")
        out[prefix + "flash"] = np.stack(
            [
                expire[:, G],
                expire[:, V],
                stay[:, G],
                stay[:, V],
                expire[:, G] * turn[:, G, V],
                expire[:, V] * turn[:, V, G],
            ],
            2,
        ).astype("f")
        out[prefix + "recover"] = both(opened * turn, held * turn, corner * turn, opened * ahead, held * ahead)
        out[prefix + "expired"] = expire
        out[prefix + "persistent"] = stay
        take = a[prefix + "valid"] & a["ok"]
        print(
            tick,
            take.sum(),
            (opened.any((1, 2)) & take).sum(),
            (held.any((1, 2)) & take).sum(),
            (expire & live & take[:, None]).sum(),
            (stay & live & take[:, None]).sum(),
        )
    with np.load(prev("data")) as ref:
        for key in ref.files:
            if key.startswith("32_"):
                np.testing.assert_array_equal(out[key], ref[key])
    np.savez(store("data"), **out)


if __name__ == "__main__":
    main()
