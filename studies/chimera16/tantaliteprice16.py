"""Tantalite. Price a five-second loss of any subset of the ten players.

Development only, fixed Smithsonite Wide state. Count price uses
only number of losses on each side, elimination and changed share.
Individual adds current strength, control of the bomb, exposure and
reach lost with each missing player. These are conditional predictions.
Integrate over forecast loss sets, never observed future casualties
in held matches. The logit for a set separates into a term indexed by
its counts and the sum of its ten membership contributions. Also
repeat the earlier prices for the first gun kill and trade for direct
comparison on the same preplant readings. No score uses later clocks
as model inputs. Five seconds ends early at round end.
"""

import numpy as np
from aragonitebank16 import window
from phosgenitevalue16 import SIGN, gap, side
from smithsonitebridge16 import (
    cues,
    economy,
    expit,
    force,
    geometry,
    groups,
    intervention,
    logistic,
    match,
    price,
    race,
    select,
    standard,
    territory,
)
from smithsonitescore16 import OUT, development, sample

FILE = OUT / "tantaliteprice-sets-local.npz"
BITS = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype("f")
COUNTS = np.arange(36)
IDS = side(BITS).astype(int) @ np.array([6, 1])
POWER = 1 << np.arange(10)


def labels(z, ticks=320):
    assert 0 < ticks <= 768
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    r, ev = window(e, z["r"], z["tick"], ticks)
    _, tick, i, j, g, kind, dmg = ev.T
    h = (kind == 1) & (j >= 0)
    lag = np.full(z["live"].shape, 999, dtype="i2")
    lag[r[h], j[h]] = tick[h] - z["tick"][r[h]]
    death = lag <= ticks
    assert not (death & ~z["live"]).any() and death.sum() == h.sum()
    assert (lag[death] > 0).all()
    return death @ POWER, lag


def values(z, body, danger):
    n = len(body)
    kills = np.stack([COUNTS // 6, COUNTS % 6], 1)
    size = side(z["live"])
    alive = (size[:, None, :] - kills).clip(0)
    shift = (alive[:, :, 0] - alive[:, :, 1]) / alive.sum(2).clip(1) - (gap(size) / size.sum(1))[:, None]
    base = np.concatenate([np.broadcast_to(kills, (n, 36, 2)), alive == 0, shift[:, :, None]], 2) * 3.0
    carrier = z["kit"][:, :, 0]
    reach = np.exp(-z["dist"][:, 0] / 825)
    p = expit(2 * gap((reach[:, :, :5] * (body + 2 * carrier)[:, None, :5]).sum(2)))
    local = body * (p[:, None] * reach[:, 0] + (1 - p)[:, None] * reach[:, 1])
    individual = np.stack([body, carrier, body * danger, local], 2) * SIGN[None, :, None] * 2
    return base, individual


def context(z, d):
    frame = d.iloc[z["r"]]
    body, danger = force(z, cues(z), "full")
    geo = geometry(z, frame)
    extra = select(z, body, danger, territory(z, frame, body, danger))
    x = np.c_[np.column_stack(economy(z, body, danger)), race(z, body, danger, geo, "contest"), extra["territory"]]
    return x, body, danger


def main():
    d = development()[0]
    z = sample()
    frame = d.iloc[z["r"]]
    x, body, danger = context(z, d)
    effects = intervention(z, body, danger)
    ev = match(z)
    idx, lag = labels(z)
    count, slot = values(z, body, danger)
    actual = count[np.arange(len(x)), IDS[idx]]
    names = (slot * BITS[idx, :, None]).sum(1)
    save = {k: z[k] for k in ("r", "tick")}
    print("five seconds", len(idx), np.bincount(BITS[idx].sum(1).astype(int)), flush=True)
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        pack = dict(
            pair=price(z, cv, x, effects, ev),
            base=np.zeros(len(x)),
            count=np.zeros((len(x), 36)),
            offset=np.zeros((len(x), 36)),
            slot=np.zeros((len(x), 10)),
        )
        for tr, te in zip(*cv, strict=True):
            u = standard(x, tr)
            u[:, 26:] *= 0.5
            y = z["win"][tr]
            a, b = u[tr], u[te]
            pack["base"][te] = expit(b @ logistic(a, y, penalty=125))
            beta = logistic(np.c_[a, actual[tr]], y, penalty=125)
            pack["count"][te] = (b @ beta[:-5])[:, None] + count[te] @ beta[-5:]
            v = logistic(np.c_[a, actual[tr], names[tr]], y, penalty=125)
            pack["offset"][te] = (b @ v[:-9])[:, None] + count[te] @ v[-9:-4]
            pack["slot"][te] = slot[te] @ v[-4:]
            chk = pack["offset"][te, IDS[idx[te]]] + (pack["slot"][te] * BITS[idx[te]]).sum(1)
            np.testing.assert_allclose(chk, np.c_[b, actual[te], names[te]] @ v, atol=1.0e-7)
        save.update({s + "_" + k: v.astype("f") for k, v in pack.items()})
        print(s, ((pack["base"] - z["win"]) ** 2).mean(), flush=True)
    np.savez_compressed(FILE, **save)


if __name__ == "__main__":
    main()
