"""Add only historical features available by the observed kill, retaining Spool's outer masks."""

import numpy as np
from crocoiteeuclasespooltrade16 import data, folds, options, predict, read
from crocoiteeuclasespooltrade16 import store as spool
from crocoiteeuclasetwillstate16 import store


def main():
    b, *_ = data()
    o = read("data", spool)
    f = read("field", spool)
    ref = read("trade", spool)
    a = read("join", store)
    i = f["i"]
    r = o["r"][i]
    base = dict(options(o, f))["now"]
    out = {}
    lag = a["dt"] / 64
    nav = a["role"][:, 4:]
    pre = a["aim"]
    for tag, extra in [
        ("base", None),
        ("lag", lag),
        ("nav", nav),
        ("wrong", a["wrong"][:, 4:]),
        ("history", np.c_[nav, lag, pre]),
        ("cue", np.c_[nav, lag, a["cue"]]),
        ("damage", np.c_[nav, f["damage"], f["risk"]]),
    ]:
        x = base if extra is None else np.c_[base, extra]
        for k, tr, te in folds(b, o["src"][i]):
            out[k + tag] = predict(x, f["reply"], r, tr, te, r >= 0, 5)
            if tag == "base":
                np.testing.assert_allclose(out[k + tag], ref[k + "nowreply"], atol=1e-6)
        print(tag, flush=True)
    np.savez(store("update"), **out)


if __name__ == "__main__":
    main()
