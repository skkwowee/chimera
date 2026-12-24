"""Transfer fixed scheduled models to every kill landmark, checking Bobbin at +32."""

import numpy as np
from crocoiteeuclasespooltrain16 import bobbin, data, estimate, folds, read, store, value, weave


def main():
    b, *_ = data()
    o = read("data", store)
    h = read("data", weave)
    f = read("field", store)
    w = read("train", store)
    ref = read("bridge", bobbin)
    out = {}
    for (k, _, te), (key, tr, _) in zip(folds(b, o["src"]), folds(b, h["src"]), strict=True):
        assert k == key
        for j, mask in enumerate(tr):
            assert not np.intersect1d(o["r"][te == j], h["r"][mask]).size
        price = value(w, k, te, f["base"])
        for tag in ["base", "now", "old", "pre", "fixed", "swap", "side"]:
            mass, direct = estimate(w, k, te, f[tag], "base" if tag == "base" else "now")
            out[k + tag + "mass"] = mass
            out[k + tag + "direct"] = direct
            out[k + tag + "chain"] = (mass * price).sum(1)
            if tag in ["base", "now"]:
                at = o["lag"] == 32
                np.testing.assert_allclose(mass[at], ref[k + tag], atol=1e-6)
                np.testing.assert_allclose(direct[at], ref[k + tag + "direct"], atol=1e-6)
    np.savez(store("apply"), **out)


if __name__ == "__main__":
    main()
