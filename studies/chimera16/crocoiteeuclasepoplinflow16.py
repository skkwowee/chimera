"""Anticipated pressure versus the next cross-fitted state value."""

import numpy as np
from crocoiteeuclasechallisbase16 import store as challis
from crocoiteeuclasechallisdrift16 import expit, log, update
from crocoiteeuclasepoplinfit16 import data, folds, read, store, weave


def designs(a, f):
    ray = read("ray", store)
    ray.update(read("lag", store))
    i, j, v = a["i"], a["u"], a["v"]
    bank = np.full((len(a["r"]), 10, 10), -1)
    bank[i, j, v] = np.arange(len(i))
    rev = bank[i, v, j]

    def net(p):
        b = np.zeros((len(a["r"]), 2))
        np.maximum.at(b, (i, j // 5), p)
        return b[:, 0] - b[:, 1]

    for name, q in ray.items():
        exposure = q * (~a["smoke0"][i, j, v, None])
        columns = []
        for segment in [exposure[:, :2], exposure[:, 2:]]:
            p = segment.mean(1) * f["focus"]
            solo = p * (1 - p[rev])
            columns.extend([net(p), net(solo * f["near"]), net(solo * ~f["clear"])])
        yield name, np.column_stack(columns)


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", store)
    z = read("grid", challis)
    fields = read("edges", challis)
    ref = read("shift", challis)
    n = int(a["size"])
    r = a["r"]
    x = np.c_[fields["motion"], fields["now"]][: len(r)]
    opts = dict(designs(a, f))
    out = {}
    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        teacher = z[k + "teacher"]
        base = log(ref[k + "direct"][:n, 0])
        for name, q in opts.items():
            inp = np.c_[x, q]
            for j in [0, 1]:
                goal = np.where(z["ok"][:, j], teacher[:, z["row"][:, j]], a["win"])
                coef = update(inp, log(teacher), goal, w, 25)[te[:n]]
                out[k + name + str(j)] = expit(base + coef[:, 0] + (coef[:, 1:] * inp[:n]).sum(1))
        print(k, flush=True)
    np.savez(store("flow"), **out)


if __name__ == "__main__":
    main()
