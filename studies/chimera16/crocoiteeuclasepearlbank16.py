"""Recover four disjoint multi-kill classes from two forecast processes."""

import numpy as np
from crocoiteeuclaseopalscore16 import graph, law, load, solve
from crocoiteeuclaseopalsense16 import FILE as SENSE
from crocoiteeuclaseopaltags16 import OUT, SPLITS, compile_process

FILE = OUT / "crocoiteeuclasepearlbank-local.npz"


def ordered(h, parts):
    normal, reply, again = parts
    allowed = normal | reply | again
    side = np.arange(50) // 25
    opp = side[:, None] != side
    classes = [reply, again, normal & opp, normal & ~opp]
    p = np.column_stack([law(h, allowed, c)[0] for c in classes])
    np.testing.assert_allclose(p.sum(1), law(h, allowed, reply)[1], atol=1e-10)
    return p


def partition(a, k, call, roster, parts):
    p = a[k]
    v = a[k + "_rate"]
    x = np.zeros((len(p), 6, 46))
    status = call(len(p), 4, np.ascontiguousarray(v.transpose(0, 3, 1, 2), dtype=float), roster, x)
    if status:
        raise ValueError(status)
    np.testing.assert_allclose(x.sum(1), np.c_[p[:, 39:], p[:, :10]], atol=1e-8)
    mass = x[:, :, :36].sum(2)
    np.testing.assert_allclose(mass[:, 2:4], solve(v)[:, -1, :2], atol=1e-8)
    return x, ordered(a[k + "_seq"], parts)


def main():
    b, *_ = load()
    call = compile_process()
    parts = graph(b)[-3:]
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    out = {}
    with np.load(SENSE) as a:
        for fold in SPLITS:
            for mode in ("pad", "step"):
                k = fold + "_" + mode
                out[k], out[k + "_order"] = partition(a, k, call, roster, parts)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
