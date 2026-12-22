"""Bastnasite. Recover Bayberry prices conditional on each casualty count.

Keep the original probability of a particular roster within each count
state and change only the mass of the count state. Preserve the exact
joint C4 recovery calculation and blending at the first injury. Check
every recovered price against the previously archived forecasts. At
unreachable states use a neutral value and reject new mass there.
Development spectator only. Only small fold price tables stay local.
"""

import time

import numpy as np
from allanitenet16 import MATRIX, SPLIT
from bayberryvalue16 import BANK, INDEX, OUT, features, inputs, load, panel, recovery, roles, setup


def path(s):
    return OUT / f"bastnasitebay-{s}-local.npz"


def main():
    z = setup()
    with np.load(BANK) as f:
        b = dict(f)
    np.testing.assert_array_equal(b["e"], z["t"]["e"])
    ok = b["active"] & ~b["held"]
    age, loc, _, _ = features(z)
    events, reward = recovery(z, b, ok)
    data = inputs(z)
    role, trans = roles(z)
    r = z["r"]
    clock = z["t"]["clock"]
    first = np.full(len(z["d"]), np.inf)
    np.minimum.at(first, r, clock)
    weight = np.where(clock > first[r], 1.0, 0.5)
    np.testing.assert_array_equal(MATRIX.argmax(1), INDEX)
    for s in SPLIT:
        start = time.monotonic()
        masks = np.zeros((len(r), 1024))
        bank = panel(z, s, data, role, trans, weight, ok, events, reward, np.c_[age, loc], masks)
        with np.load(OUT / f"bayberryvalue-{s}-local.npz") as f:
            np.testing.assert_array_equal(f["e"], z["t"]["e"])
            np.testing.assert_allclose(bank["bay"], f["bay"], atol=1e-7)
        law = load(z["t"], s, "joint")[0]
        count = law @ MATRIX
        conditional = ((law * masks) @ MATRIX) / count.clip(1e-80)
        base = bank["objective"]
        cost = base[:, None] + weight[:, None] * (conditional - base[:, None])
        cost[count == 0] = 0.5
        np.testing.assert_allclose((count * cost).sum(1), bank["bay"], atol=1e-7)
        out = dict(r=r, e=z["t"]["e"], cost=cost, active=count > 0, base=base, bay=bank["bay"], weight=weight, free=ok)
        if not path(s).exists():
            np.savez(path(s), **out)
        with np.load(path(s)) as f:
            for k, a in out.items():
                np.testing.assert_array_equal(f[k], a)
        print(s, round(time.monotonic() - start, 2), flush=True)
        del masks, law


if __name__ == "__main__":
    main()
