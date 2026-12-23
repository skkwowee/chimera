"""Direct winner baselines with elapsed clock, team resources and ally proximity."""

import numpy as np
from crocoiteeuclasedriftlive16 import models
from crocoiteeuclasedriftlogit16 import solve
from crocoiteeuclasedriftslot16 import ledger, markers, rotate
from crocoiteeuclaseemberhazard16 import drift
from crocoiteeuclasefoamtime16 import SPLITS, load, store


def sets(b, z, c, delay, count):
    row, slot, x, _ = markers(b, z, c, delay, count)
    k = str(delay) + "_"
    u = b["s"]
    tick = z["t"][u] + 32 + delay
    elapsed = (tick - z["start"][u]) / 64
    t = np.column_stack([((elapsed - a) / 15).clip(0, 1) for a in (30, 55, 70, 80, 90, 100)])
    live = np.zeros((len(u), 10), bool)
    live[row, slot] = True

    def place(v):
        q = np.zeros_like(live, float)
        q[row, slot] = v
        return q

    hp, gear, armor = [place(x[:, a]) for a in (3, 4, 5)]

    def totals(q):
        return q.reshape(-1, 2, 5).sum(2)

    n = totals(live)

    def stats(q):
        return np.c_[q, q[:, 0] - q[:, 1]]

    resource = np.hstack(
        [stats(totals(v)) for v in (np.sqrt(hp), hp * gear, armor, (gear > 0.7) * live, (hp < 0.5) * live)]
    )
    countshape = np.c_[
        stats(np.log1p(n)), stats((n == 1) * 1.0), stats((n == 2) * 1.0), stats(n**2), np.minimum(n[:, 0], n[:, 1])
    ]
    yield "time", t
    yield "shape", countshape
    yield "stock", resource
    base = np.c_[t, countshape, resource]
    yield "both", base
    late = t[:, 3, None]
    yield "pressure", np.c_[base, late * stats(n), late * resource]
    j = c[k + "new"]
    pos = z["x"][u[j], np.where(z["off"] == 32)[0].item(), :, :3].astype(float)
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=3)
    ally = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    nearby = (np.exp(-dist / 700) * live[:, None, :] * ally * ~np.eye(10, dtype=bool)).max(2) * live
    last = 32 + delay
    fire = count("shot", last - 32, last) > 0
    walk = count("step", last - 32, last) > 0
    for tag, p in (("link", nearby), ("rotate", nearby[np.arange(len(u))[:, None], rotate(live)])):
        shape = np.hstack([stats(totals(v * p)) for v in (live, gear, hp, fire, walk)])
        yield tag, np.c_[base, shape, late * shape]


def main():
    b, z, _, _ = load()
    count = ledger(b, z)
    with np.load(drift("data")) as f:
        f = dict(f)
    with np.load(drift("clock")) as c:
        c = dict(c)
    with np.load(drift("stream")) as v:
        v = dict(v)
    out = {}
    for delay in (96, 192, 320):
        k = str(delay) + "_"
        s, a = next((x, y) for tag, x, y in models(f, c, v, delay) if tag == "flags")
        for tag, h in sets(b, z, c, delay, count):
            for split in SPLITS:
                out[k + split + "_" + tag] = solve(b, split, np.c_[s, h, a], c[k + "live"], s.shape[1] + h.shape[1])
        print(delay)
    np.savez(store("roster"), **out)


if __name__ == "__main__":
    main()
