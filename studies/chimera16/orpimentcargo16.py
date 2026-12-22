"""Orpiment. Cache the carrier extension and folded plant prices.

Keyed to the exact readings and casualty laws of Orpiment Bank.
The GPU will see only carrier features, never fitted probabilities.
Reserve the latter for fixed held comparisons. Development only.
"""

import numpy as np
from orpimentbank16 import OUT, read
from orpimentvalue16 import details, grid, groups, price
from rhodonitecue16 import load

FILE = OUT / "orpimentcargo-input-local.npz"


def main():
    z = read()
    d, t = load()
    h = (t["pair"] > 16).all(1) & (t["remaining"] > 16) & (t["tick"] + 16 < t["plant"])
    h &= ((t["x"][:, 4, :, 5] > 0) == ((t["now"][:, :, 5] > 0) & (t["lag"] > 16))).all(1)
    o = {k: v[h] for k, v in t.items()}
    np.testing.assert_array_equal(o["tick"] + 16, z["tick"])
    np.testing.assert_array_equal(o["r"], z["r"])
    o["frame"] = d.iloc[o["r"]].reset_index(drop=True)
    o["frame"]["seconds"] = z["time"]
    o.update(cur=z["cur"], live=z["live"])
    m = details(o)
    assets, forms = grid(o, z["dist"], z["remain"], m)
    plant = z["case"] == 0
    keys = ["r", "tick"]
    save = {k: z[k] for k in keys}
    start = forms["stock"].shape[2]
    for k in ("full", "rotate", "reverse", "fixed", "shift", "lag"):
        save[k] = forms[k][:, :, start:].astype("f")
    save["state"] = forms["state"].shape[2] - start
    save["basic"] = forms["holder"].shape[2] - start
    save["zone"] = m["zone"]
    save["drop"] = m["drop"]
    forms = {k: forms[k] for k in ("full", "reverse", "rotate")}
    for s, cv in groups(d, o):
        p, q = price(o, assets, forms, z["truth"], z[s], plant, cv, "teams")
        save[s] = q
        print(s, ((p["plant"]["full"] - plant) ** 2).mean(), flush=True)
        np.testing.assert_allclose((q * z[s]).sum(1), p["plant"]["full"])
    np.savez_compressed(FILE, **save)


if __name__ == "__main__":
    main()
