"""Forecast first gun casualty side at fixed activity, and direct winner with the same inputs."""

import numpy as np
from crocoiteeuclasejoltwin16 import store as jolt
from crocoiteeuclaseknellprice16 import design
from crocoiteeuclaselumenrisk16 import drift, fields, fit, ledger, load, load_data, markers, raw
from crocoiteeuclasemeritfactor16 import SPLITS, lumen, store
from scipy.special import expit


def signed(a):
    return np.c_[a[:, :5].sum(1) - a[:, 5:].sum(1), a[:, :5].max(1) - a[:, 5:].max(1)]


def options(b, z, q, c):
    row, slot, x, opt = markers(b, z, c, 192, ledger(b, z))
    i = np.searchsorted(q, row)
    lm = np.zeros((len(q), 10), bool)
    lm[i, slot] = True
    act = np.zeros((len(q), 10, 8))
    act[i, slot] = opt["all"][:, ::3]
    quiet = (act[:, :, 1] + act[:, :, 5] == 0) & lm
    with np.load(jolt("pool")) as a:
        base = np.c_[a["192_stock"][q], a["192_activity"][q]]
    yield "stock", base
    with np.load(lumen("snap")) as f:
        for name, age, wrong in (("aim", 0, False), ("wrong", 0, True), ("lag", 16, False)):
            s = raw(f, "all", age)
            u = fields(s, lm, act, wrong)
            pos = signed(u["dist"])
            gaze = signed(u["aim"])
            support = signed(np.concatenate([u["ready"], u["ally"]], 2))
            calm = signed(u["aim"][:, :, [1, 3]] * quiet[:, :, None])
            if name == "aim":
                yield "range", np.c_[base, pos]
                yield "axis", np.c_[base, pos, gaze]
                yield "help", np.c_[base, pos, gaze, support]
            yield name, np.c_[base, pos, gaze, calm]


def main():
    b, z, _, _ = load()
    f, designs = load_data()
    with np.load(store("factor")) as a:
        q = a["q"]
    with np.load(drift("clock")) as a:
        c = dict(a)
    valid = f["keep"][q]
    hit = f["y"][q].any(1)
    y = f["y"][q, 25:].any(1)
    direct = next(x for tag, x, _ in design(b, z, *designs["flags"], c) if tag == "direct")[q]
    out = {}
    for name, x in options(b, z, q, c):
        if name == "stock":
            width = x.shape[1]
        for split in SPLITS:
            tr = b[split + "_tr"][:, q] & valid
            te = b[split + "_te"][:, q].argmax(0)
            for key, inputs, target, mask in (
                ("first", x, y, tr & hit),
                ("win", np.c_[direct, x[:, width:]], b["win"][q], tr),
            ):
                w = fit(inputs, target, mask, 120)[te]
                out[split + "_" + name + "_" + key] = expit(w[:, 0] + (w[:, 1:] * inputs).sum(1))
        print(name)
    np.savez(store("side"), **out)


if __name__ == "__main__":
    main()
