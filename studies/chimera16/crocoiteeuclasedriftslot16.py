"""Shared player survival regressions with correct and reassigned histories at later reads."""

import numpy as np
from crocoiteeuclasedriftclock16 import load, store
from crocoiteeuclasedriftnet16 import SPLITS, fit, gpu
from crocoiteeuclasedriftstream16 import ledger, rotate

MODES = ("base", "early", "late", "all", "wrong", "stale", "sound", "damage", "response", "swap")


def markers(b, z, c, delay, count):
    k = str(delay) + "_"
    read = delay + 32
    j = c[k + "new"]
    age = c[k + "age"]
    x = z["x"][b["s"][j], np.where(z["off"] == 32)[0].item()]
    after = read - age[:, None]
    live = b["alive"][j] & (count("kill", after, read) == 0)
    hp = (x[:, :, 5] - count("hurt", after, read)).clip(0, 100) * live / 100
    gear = x[:, :, 7] / 4500 * live
    row, slot = np.where(live & c[k + "live"][:, None])
    rot = rotate(live)
    team = slot // 5
    ally = live.reshape(-1, 2, 5).sum(2)

    def context(v):
        total = v.reshape(-1, 2, 5).sum(2)
        return total[row, team], total[row, 1 - team]

    base = np.c_[
        team,
        ally[row, team],
        ally[row, 1 - team],
        hp[row, slot],
        gear[row, slot],
        x[row, slot, 6] / 100,
        slot == b["killer"][j[row]],
        *context(hp),
        *context(gear),
        c[k + "clock"][row],
    ]

    def cue(t, wrong=False):
        q = []
        for name, scale in (("step", 1), ("shot", 3), ("hurt", 60), ("give", 60)):
            v = np.minimum(count(name, t - 16, t) / scale, 1) * live
            own = v[row, rot[row, slot] if wrong else slot]
            same, enemy = context(v)
            q.extend([own, same - own, enemy])
        return np.column_stack(q)

    a = cue(read - 16)
    p = cue(read)
    u = cue(read - 16, True)
    signal = np.c_[a, p]

    def react(v):
        return np.c_[
            v[:, [0, 3, 6, 9]] * p[:, 3, None],
            v[:, [3, 6]] * p[:, 4, None],
            v[:, [2, 5, 8, 11]] * p[:, 3, None],
            p[:, 3] * hp[row, slot],
        ]

    return (
        row,
        slot,
        base,
        dict(
            base=signal[:, :0],
            early=a,
            late=p,
            all=signal,
            wrong=np.c_[u, cue(read, True)],
            stale=np.c_[cue(read - 32), a],
            sound=np.c_[a[:, :6], p[:, :6]],
            damage=np.c_[a[:, 6:], p[:, 6:]],
            response=np.c_[signal, react(a)],
            swap=np.c_[signal, react(u)],
        ),
    )


def main():
    b, z, _, _ = load()
    count = ledger(b, z)
    with np.load(store("clock")) as f:
        c = dict(f)
    out = {}
    for delay in (96, 192, 320):
        k = str(delay) + "_"
        row, slot, x, options = markers(b, z, c, delay, count)
        out[k + "row"] = row
        out[k + "slot"] = slot
        lag = c["lag"][row, slot] - delay
        assert (lag > 0).all()
        y = (lag[:, None] <= np.array([32, 96, 192])).astype(float)
        out[k + "y"] = y
        folds = {s + t: b[s + t][:, row] for s in SPLITS for t in ("_tr", "_te")}
        for name in MODES:
            data = gpu(np.c_[x, options[name]])
            for split in SPLITS:
                p = fit(folds, split, data, y, np.ones(len(y), bool), x.shape[1])
                out[k + split + "_" + name] = p.clip(0, 1)
        print(delay, len(row))
    np.savez(store("slot"), **out)


if __name__ == "__main__":
    main()
