"""Which site is less defended when the C4 carrier can get there?"""

import numpy as np
from crocoiteeuclasegalefield16 import ITEMS, ROUTE, fields, roles, rotate
from crocoiteeuclasegalenet16 import OUT, SPLITS, load, target, torch, train

FILE = OUT / "crocoiteeuclasegalerace-local.npz"


def race(b, z):
    f = fields(b, z)
    with np.load(ROUTE) as bank:
        a = bank["now"][:, :, :, 0]
        old = bank["old"][:, :, :, 0]
        line = bank["now"][:, :, :, 1]
    with np.load(ITEMS) as bank:
        carrier = bank["inv"][:, 1, :, 0].astype(bool)
    live = b["alive"]
    wrong = rotate(live)
    ix = np.arange(len(live))[:, None]
    _, risk = roles(b, z)

    def describe(v, who, flip=False):
        access = (v * who[:, :, None]).sum(1)
        mix = access**3
        mix /= mix.sum(1, keepdims=True).clip(1e-12)
        if flip:
            mix = mix[:, ::-1]

        def focus(x):
            return (mix * x).sum(1)

        # Smooth arrival order via path-length ratios; no assumptions on future paths.
        delta = np.log(v.clip(1e-8)) - np.log(access.clip(1e-8))[:, None, :]
        early = 1 / (1 + np.exp(-3 * delta)) * live[:, :, None]
        t, c = early[:, :5], early[:, 5:]
        clear = (1 - c).prod(1)
        rival = v[:, 5:].max(1)
        friendly = (v * (~who)[:, :, None])[:, :5].max(1)
        local = np.c_[focus(t.sum(1)), focus(c.sum(1)), focus(clear), focus(c.max(1)), focus(friendly), focus(rival)]
        return local

    t, c = a[:, :5].sum(1), a[:, 5:].sum(1)
    balance = t - c
    best = balance.max(1)
    peak = a[:, :5].max(1) - a[:, 5:].max(1)
    spread = np.c_[best, peak.max(1), (t * c).sum(1)]
    contest = describe(a, carrier)
    access = (a * carrier[:, :, None]).sum(1)
    exact = f["team"].copy()
    weights = access**3
    weights /= weights.sum(1, keepdims=True).clip(1e-12)
    exact[:, 6] += access.max(1) - (weights * access).sum(1)

    def pressure(v):
        return v[:, :5].sum(1) - v[:, 5:].sum(1)

    order = balance.argmax(1)

    def pick(x):
        return x[np.arange(len(x)), order]

    swing = np.c_[pick(pressure(a - old)) * 4, pick(pressure(a * risk[:, :, None]))]
    joint = np.c_[exact, spread]
    return dict(
        bare=f["bare"],
        team=f["team"],
        exact=exact,
        spread=spread,
        best=best[:, None],
        race=contest,
        joint=joint,
        strong=np.c_[joint, contest],
        line=np.c_[joint, describe(line, carrier)],
        swap=np.c_[joint, describe(a, carrier[ix, wrong])],
        flip=np.c_[joint, describe(a, carrier, True)],
        move=np.c_[joint, swing],
        quiet=np.c_[exact, f["focus"]],
    )


def main():
    b, z, d, plan = load()
    design = race(b, z)
    out = {}
    for split in SPLITS:
        out.update({split + "_" + k: v for k, v in train(b, target(b, z), design, split).items()})
        print(split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
