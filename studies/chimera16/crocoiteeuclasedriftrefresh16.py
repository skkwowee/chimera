"""Compare fixed-delay refresh rules. Realized outcomes enter training targets only."""

import numpy as np
from crocoiteeuclasedriftclock16 import DELAYS, load, store
from crocoiteeuclasedriftnet16 import SPLITS, fit, gpu


def models(f, c, delay):
    k = str(delay) + "_"
    idx = c[k + "new"]
    age = c[k + "age"][:, None]
    state = f["32_state"]
    geo = f["32_geometry"]
    flags = np.c_[f["32_early"], f["32_recent"]]
    wrong = np.c_[f["32_wrong"], f["32_swap"]]
    full = np.c_[geo, flags]
    now = np.c_[state[idx], c[k + "clock"]]
    forget = np.exp(-age / 48)
    gate = age <= 32
    yield "frozen", state, full
    yield "clock", np.c_[state, c[k + "clock"]], full
    yield "state", now, None
    yield "old", now, full
    yield "geometry", now, geo[idx]
    yield "fresh", now, full[idx]
    yield "fade", now, full[idx] * forget
    yield "gate", now, full[idx] * gate
    yield "wrong", now, np.c_[geo[idx], wrong[idx]] * forget
    yield "line", now, geo[idx] * forget
    yield "past", now, full * forget
    yield "mixed", now, np.c_[geo[idx] * forget, flags * forget]


def main():
    b, _, _, _ = load()
    with np.load(store("data")) as f:
        f = dict(f)
    with np.load(store("clock")) as c:
        c = dict(c)
    out = {}
    for delay in DELAYS:
        k = str(delay) + "_"
        keep = c[k + "live"]
        y = c[k + "net"]
        target = np.c_[b["win"], y, y > 0, y < 0].astype(float)
        for name, s, fields in models(f, c, delay):
            x = gpu(s if fields is None else np.c_[s, fields])
            for split in SPLITS:
                out[k + split + "_" + name] = fit(b, split, x, target, keep, s.shape[1])
        print(delay)
    np.savez(store("refresh"), **out)


if __name__ == "__main__":
    main()
