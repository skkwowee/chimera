"""Phosgenite. After the first kill, who answers it or falls next?

Use Aragonite's development readings. Keep exactly its unique first
opposing gun kill and trade rules. A double means another opposing gun
kill by that same killer strictly later, through 96 ticks or round end.
Credit the first additional victim, lower slot on a tie. Both a double
and a trade are possible. Each of the four teammates of the potential
victim has three options, neither role, trader, or second victim.
One player cannot be both. Intervening action elsewhere is allowed.

Append just the observed training edge per reading for efficiency.
The independent prediction list includes every feasible rival pairing
on the +2 s cohort, whether a kill happened or not. No conditioning on
a future event enters this list or its features.
"""

import numpy as np
from aragonitebank16 import OUT, read, window
from aragonitefeatures16 import A, B

FILE = OUT / "phosgenitebank-roster-local.npz"
C = np.stack([5 * (B // 5) + (B + j) % 5 for j in range(1, 5)], 1)
assert np.all((A[:, None] // 5 != C // 5) & (B[:, None] != C))


def labels(z):
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    _, _, i, j, g, k, _ = e.T
    gun = e[(k == 1) & (g == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)]
    a, ev = window(gun, z["r"], z["tick"] + z["lag"], 96)
    _, t, i, j, _, _, _ = ev.T
    lag = t - z["tick"][a] - z["lag"][a]
    assert ((lag > 0) & (lag <= 96)).all()
    match = (j == z["src"][a]) & (i != z["dst"][a])
    trade = np.full(len(z["r"]), -1)
    trade[a[match]] = i[match]
    np.testing.assert_array_equal(trade, z["back"])
    chosen = i == z["src"][a]
    first = np.full(len(trade), 9999)
    np.minimum.at(first, a[chosen], 10 * lag[chosen] + j[chosen])
    z.update(second=np.where(first == 9999, -1, first % 10), again=first // 10)
    assert not ((trade >= 0) & (trade == z["second"])).any()
    return z


def setup(z):
    valid = z["live"][:, A] & z["live"][:, B]
    ix, edge = np.where(valid & (z["age"] == 128)[:, None])
    chosen = np.flatnonzero(z["src"] >= 0)
    event = z["src"][chosen] * 5 + z["dst"][chosen] % 5
    assert valid[chosen, event].all()
    np.testing.assert_array_equal(B[event], z["dst"][chosen])
    return dict(row=np.r_[chosen, ix], edge=np.r_[event, edge], cut=len(chosen), hold=np.flatnonzero(z["age"] == 128))


def main():
    z = read()
    grid = setup(z)
    z = labels(z)
    cut = grid["cut"]
    ix = grid["row"][:cut]
    seats = C[grid["edge"][:cut]]
    y = []
    for actor in ("back", "second"):
        who = z[actor][ix]
        hit = seats == who[:, None]
        np.testing.assert_array_equal(hit.sum(1), who >= 0)
        assert (z["live"][ix[:, None], seats] | ~hit).all()
        y.append(np.where(who < 0, 4, hit.argmax(1)))
    code = 5 * y[0] + y[1]
    clock = np.searchsorted([32, 64, 128], z["lag"][ix])
    print("training, held edges", cut, len(grid["row"]) - cut)
    for age in (0, 64, 128):
        a = z["age"] == age
        print(
            age,
            a.sum(),
            (a & z["trade"]).sum(),
            (a & (z["second"] >= 0)).sum(),
            (a & z["trade"] & (z["second"] >= 0)).sum(),
        )
    np.savez_compressed(FILE, **grid, code=code, clock=clock, **{k: z[k] for k in ("r", "tick", "second", "again")})


def load():
    z = read()
    with np.load(FILE) as f:
        for k, v in {**setup(z), **{k: z[k] for k in ("r", "tick")}}.items():
            np.testing.assert_array_equal(f[k], v)
        z.update(second=f["second"], again=f["again"])
        g = {k: f[k] for k in ("row", "edge", "cut", "hold", "code", "clock")}
    g["cut"] = int(g["cut"])
    return z, g


if __name__ == "__main__":
    main()
