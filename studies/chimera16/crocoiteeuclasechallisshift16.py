"""Learn log-odds corrections on scheduled reads. Apply unchanged to both evaluation clocks."""

import numpy as np
from crocoiteeuclasechallisbase16 import data, folds, load, read, store, train
from crocoiteeuclasechallisdrift16 import expit, log, update


def designs(f):
    m = f["motion"]
    yield "motion", m
    for tag in ["now", "old", "swap"]:
        yield tag, np.c_[m, f[tag]]
        yield tag + "group", np.c_[m, f[tag], f[tag + "group"]]
    for name in ["cue", "fake"]:
        yield name, np.c_[m, f["now"], f[name]]


def main():
    b, *_ = data()
    a, o, g, z, c, ix, r, y, h, x, *_ = load()
    f = read("edges", store)
    q = read("grid", store)
    ref = read("base", store)
    n = int(a["size"])
    size = len(a["r"])
    out = dict(y=np.r_[a["win"][:n], y])
    for (k, tr, te), (_, _, held) in zip(folds(b, a["src"]), folds(b, o["src"][ix]), strict=True):
        test_id = np.r_[te[:n], held]
        w = tr / np.bincount(a["r"])[a["r"]]
        w *= 500 / w.sum(1, keepdims=True)
        coef = train(a["rich"], a["win"], a["r"], tr, test_id)
        base = coef[:, 0] + (np.vstack([a["rich"][:n], x]) * coef[:, 1:]).sum(1)
        np.testing.assert_allclose(expit(base[n:]), ref[k + "direct"], atol=1e-6)
        teacher = q[k + "teacher"]
        offset = log(teacher)
        labels = np.where(q["ok"], teacher[:, q["row"]], a["win"][:, None])
        labels = np.dstack([labels, np.broadcast_to(a["win"], tr.shape)])
        out[k + "direct"] = np.repeat(expit(base[:, None]), 4, axis=1)
        for name, field in designs(f):
            test = np.vstack([field[:n], field[size:]])
            vals = []
            for j in range(4):
                w1 = update(field[:size], offset, labels[:, :, j], w, 25)[test_id]
                vals.append(expit(base + w1[:, 0] + (w1[:, 1:] * test).sum(1)))
            out[k + name] = np.column_stack(vals)
        print(k, flush=True)
    np.savez(store("shift"), **out)


if __name__ == "__main__":
    main()
