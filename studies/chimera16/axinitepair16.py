"""Axinite. Build every live gun interaction around a fresh injury.

Three ages share whole-game folds. For each slot, columns represent
five opponents in stable within-side order. Wall, smoke, flash, scope
and estimated aim are spectator features, as are pair interactions and
earlier observed fire. Targets use only the next 128 ticks to round
end. A surviving trade here kills an opponent who has already got a
gun kill since the pause. It need not avenge the original wound.
"""

import numpy as np
import pandas as pd
from axinitebank16 import CACHE
from ilmenitebank16 import OUT, development, geometry, read
from tourmalinitebank16 import load as source

BANK = CACHE / "axinitepair-local.npz"
I = np.arange(10)
J = 5 * (1 - I // 5)[:, None] + np.arange(5)[None, :]


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def events(z):
    n = len(z["r"])
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    count = hi - lo
    r = np.repeat(np.arange(n), count)
    at = np.arange(len(r)) + (lo + count - count.cumsum())[r]
    dt = raw[at, 1] - z["tick"][r] - z["age"][r]
    sel = (dt > -32) & (dt <= 128)
    r, dt = r[sel], dt[sel]
    i, j, gun, kind, hp = raw[at[sel], 2:].T
    opp = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1)
    hit = opp & (kind == 0) & (hp > 0)
    kill = opp & (kind == 1)

    def earliest(ok):
        a = np.full((n, 10, 5), 999, dtype=np.int16)
        m = ok & (dt > 0)
        np.minimum.at(a, (r[m], i[m], j[m] % 5), dt[m])
        return a

    damage = earliest(hit)
    frag = earliest(kill)
    counter = earliest(kill & (frag.min(2)[r, j.clip(0, 9)] < dt))
    survived = z["ten_death"][:, :, None] > 128
    dead = frag <= 128
    retaliation = counter <= 128
    y = np.stack([damage <= 32, damage <= 128, dead, dead & survived, retaliation, retaliation & survived], 3)
    np.testing.assert_array_equal(y.any(2), z["ten_y"][:, :, [5, 6, 7, 8, 9, 10]])
    earlier = np.zeros((n, 10, 5, 2), "f")
    past = hit & (dt <= 0)
    np.add.at(earlier, (r[past], i[past], j[past] % 5, (dt[past] <= -8).astype(int)), hp[past] / 100)
    return dict(edge_y=y, damage=damage, frag=frag, counter=counter), earlier


def main():
    z = source()
    b = read()
    d = development()[0]
    ix = pd.MultiIndex.from_arrays([b[k] for k in ("r", "tick", "j")]).get_indexer(
        pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v")])
    )
    assert ix.min() >= 0
    output, hist = events(z)
    parts = []
    for h in (0, 16, 32):
        m = z["age"] == h
        a = dict(r=z["r"][m], tick=z["tick"][m] + h - 16)
        x, g = geometry(a, d, dict(b, off=b["off"] + 16 - h), ix[m])
        np.testing.assert_array_equal(z["ten_live"][m], x[:, -1, :, 5] > 0)

        def select(q):
            return q[:, I[:, None], J, :]

        view = select(g["ten_view"])
        wall = select(g["ten_wall"])
        plain = select(g["ten_plain"])
        spatial = select(g["ten_space"])
        features = np.concatenate(
            [
                spatial,
                wall[:, :, :, [0, 2, 4, 5]],
                plain[:, :, :, [0, 2, 4, 5]],
                view[:, :, :, [0, 2, 4, 5, 6, 7, 9, 12, 13, 14]],
                hist[m],
            ],
            3,
        )
        parts.append(features)
        print(h, features.shape, flush=True)
        del g
    output.update({k: z[k] for k in ("r", "v", "tick", "age")})
    valid = z["ten_live"][:, :, None] & z["ten_live"][:, J]
    output.update(edge=np.concatenate(parts), valid=valid)
    assert not output["edge_y"][~valid].any()
    print(output["edge_y"].sum((0, 1, 2)), valid.sum(), flush=True)
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(output) == set(f)
            for k, v in output.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **output)


if __name__ == "__main__":
    main()
