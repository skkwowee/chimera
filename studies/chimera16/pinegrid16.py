"""Development features at every Oak pause, in its fixed site order.

Use current equipment and the surviving players' inventory history.
Decreases may reflect drops. The route features compare each half-second
change to measured 3D displacement, keeping straight-line change as a
fallback for large graph jumps. This limits a change in a feature, not
the positions or the site label. No future player choice enters here.
"""

import numpy as np
from costhurt16 import family
from gapfresh16 import rotate
from history16 import OUT, development
from oaknet16 import read

FILE = OUT / "pinegrid-local.npz"


def build(z, h):
    r = z["r"]
    live = z["live"]
    n = len(r)
    row = np.arange(n)
    c = z["carrier"]
    who = rotate(live)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r].astype("f")
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r].astype(bool)
    np.testing.assert_array_equal(inv[:, -1, :, 0], c)
    with np.load(OUT / "costhurt-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        held = family(f["held"])
        helmet = f["helmet"]
    with np.load(OUT / "radargrid-local.npz") as f:
        order = np.c_[z["focus"], 1 - z["focus"]]
        dist = f["dist"][r][row[:, None], order]
        nav = f["nav"][r][row[:, None], order]
    route, line = dist[..., 0], dist[..., 1]
    np.testing.assert_array_equal(route[:, 0, -1], z["near"])
    x = h[r, -5:, :, :3]
    motion = np.linalg.norm(np.diff(x, axis=1), axis=3)
    delta = -np.diff(route, axis=2)
    straight = -np.diff(line, axis=2)
    np.testing.assert_allclose(delta[:, 0, -1], 125 * z["move"][:, :, 0], atol=0.001)
    bound = motion[:, None] + 40
    jump = (abs(delta) > bound) | ~nav[:, :, 1:] | ~nav[:, :, :-1]
    fixed = np.where(jump, straight, delta).clip(-bound, bound) / 125
    main, other = route[:, :, -1].transpose(1, 0, 2)

    def pack(*args):
        return np.stack(np.broadcast_arrays(*args), 2).astype("f") * live[:, :, None]

    def geometric(step, k):
        u, v = step[:, :, k].transpose(1, 0, 2)
        a, b = step[:, :, k - 1].transpose(1, 0, 2)
        m = z["move" if k == -1 else "back"].copy()
        m[:, :, :4] = pack(u, v, a, b)
        m[:, :, 9:] = pack(np.exp(-main / 650) * u, u * c)
        return m

    safe = geometric(fixed, -1)
    prior = geometric(fixed, -3)
    basic = geometric(straight / 125, -1)

    def smooth(k):
        run = fixed[:, :, k - 1 : k + 1 if k != -1 else None].mean(2)
        toward = straight[:, :, k] / 125
        return pack(
            line[:, 0, -1] / 1600,
            line[:, 1, -1] / 1600,
            (main - line[:, 0, -1]) / 1200,
            (other - line[:, 1, -1]) / 1200,
            run[:, 0],
            run[:, 1],
            toward[:, 0],
            toward[:, 1],
            jump[:, 0, k],
            jump[:, 1, k],
            run[:, 0] * np.exp(-main / 650),
            run[:, 0] * c,
        )

    def belts(k):
        val = inv[:, k]
        spent = (-np.diff(inv[:, k - 4 : k + 1 if k != -1 else None, :, 1:6], axis=1)).clip(0)
        assert spent.shape[1] == 4
        recent = spent[:, -2:].sum((1, 3))
        earlier = spent[:, :2].sum((1, 3))
        supply = val[:, :, 1:6].sum(2)
        return pack(
            val[:, :, 1],
            val[:, :, 2],
            val[:, :, 3],
            val[:, :, 4:6].sum(2),
            supply,
            supply == 0,
            supply >= 3,
            recent,
            earlier,
            spent[:, :, :, 1].sum(1),
            spent[:, :, :, 0].sum(1),
            used_near(recent + earlier),
        )

    def used_near(q):
        return (q > 0) * np.exp(-main / 850)

    now = hand[:, -1]
    item = now[:, :, 0]
    ready = (item >= 4) & (now[:, :, 1] > 0) & (now[:, :, 2] == 0)
    kits = pack(
        *[held == k for k in range(1, 9)],
        helmet,
        now[:, :, 2],
        (now[:, :, 1] / 20).clip(0, 1.5),
        item == 1,
        item == 2,
        item == 3,
        ready,
        ready & (now[:, :, 1] <= 3),
        zone[:, -1],
        zone[:, -5:].mean(1) * c,
        ((hand[:, :-1, :, 0] == 2).any(1)) & ready,
        c & (inv[:, -5, :, 0] == 0),
    )
    with np.load(OUT / "passagegrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        value = f["base"].astype("f")
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        b = f["state"].reshape(n, 2, 5, 5, -1)
        danger = (b[..., 16] * (b[..., 0] + b[..., 9]) * b[..., 2])[:, ::-1].max(2).reshape(n, 10)

    def reaction(t, advance):
        fire = t[:, :, 2:4].sum(2) > 0
        signal = t[:, :, [0, 4, 6]].sum(2) > 0
        cue = t[:, :, 0] > 0
        view = t[:, :, 6] > 0
        pain = t[:, :, 4] > 0
        push = advance[:, :, 0]
        turn = advance[:, :, 6]
        return pack(
            signal * push,
            signal * turn,
            fire * push,
            view * push,
            cue * push,
            pain * push,
            danger,
            danger * ready,
            danger * (item == 2),
            signal * ready,
            signal * (item == 2),
            signal * danger,
        )

    def swapped(m):
        return m[row[:, None], who] * live[:, :, None]

    kit = belts(-1)
    act = reaction(z["action"], safe)
    return dict(
        r=r,
        safe=safe,
        prior=prior,
        line=basic,
        extra=smooth(-1),
        oldextra=smooth(-3),
        stock=kit,
        earlier=belts(-5),
        peer=swapped(kit),
        hand=kits,
        otherhand=swapped(kits),
        react=act,
        reactold=reaction(z["stale"], prior),
        reactother=swapped(act),
        value=value,
        jump=jump[:, 0, -1] & live,
        severe=(abs(delta[:, 0, -1]) > 400) & live,
    )


if __name__ == "__main__":
    d, h = development()[:2]
    z = read()
    a = build(z, h)
    assert all(np.isfinite(v).all() for v in a.values())
    assert a["severe"].sum() == 696
    print("Changed", a["jump"].sum(), "large", a["severe"].sum(), "of", z["live"].sum())
    i = np.flatnonzero(z["r"] == 9808).item()
    print("Nuke", z["move"][i, 9, 0] * 125, a["safe"][i, 9, 0] * 125)
    np.savez(FILE, **a)
