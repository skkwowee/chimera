"""Compose nine mutually exclusive next-death, side and return branches prospectively."""

import numpy as np
from crocoiteeuclasehankdistill16 import data, filament, folds, read
from crocoiteeuclasetwillstate16 import ply, store


def main():
    b, d, src, *_ = data()
    c = read("clock", store)
    q = read("reply", store)
    a = read("short", store)
    z = read("allocate", ply)
    h = read("late", ply)
    s = read("side", ply)
    g = read("route", ply)
    old = read("pair", filament)
    j = read("convert", filament)
    base = read("survive", ply)
    i = a["i"]
    forward, reverse = j["forward"], j["reverse"]
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    np.testing.assert_array_equal(i, old["i"][forward])
    np.testing.assert_array_equal(a["u"], old["u"][forward])
    np.testing.assert_array_equal(a["v"], old["u"][reverse])
    np.testing.assert_array_equal(i, z["i"])
    np.testing.assert_array_equal(a["y"] | z["y"], old["y"][forward] | old["y"][reverse])
    out = {}

    def total(y):
        return np.add.reduceat(y, first, axis=0)

    for k, _, _ in folds(b, src):
        full = 1 - g[k + "focusmass"][:, 0]
        clocks = {
            "joint": (full * c[k + "fast"], full * (1 - c[k + "fast"])),
            "race": (h[k + "focusfast"] * c[k + "gun"], h[k + "focuschain"]),
            "first": (c[k + "short"], (1 - c[k + "short"]) * c[k + "long"]),
        }
        for tag in [
            "space",
            "sight",
            "team",
            "false",
            "cue",
            "other",
            "flat",
            "blend",
            "raw",
            "separate",
            "shared",
            "path",
            "fakepath",
        ]:
            parts = []
            for when, bucket, p in [("short", "early", a), ("long", "late", z)]:
                name = tag if tag in ["space", "sight", "team", "false", "cue", "other"] else "team"
                direction = q[k + name + when + "side"]
                pair = p[k + ("now" if tag == "path" else "wrong" if tag == "fakepath" else "route")]
                d0 = np.c_[pair * direction, pair * (1 - direction)]
                marginal = total(d0)
                desired = s[k + "duelside"]
                if tag == "separate":
                    desired = c[k + "support" + bucket]
                if tag == "raw":
                    desired = marginal[:, 0]
                if tag == "blend":
                    desired = 0.5 * (marginal[:, 0] + desired)
                if tag == "flat":
                    d0 = np.c_[pair, pair]
                mass = d0 / total(d0)[i].clip(1e-12) * np.c_[desired, 1 - desired][i]
                ret = base[k + "allreturn"] if tag == "shared" else q[k + name + when + "return"]
                back = total(mass * np.c_[ret[forward], ret[reverse]])
                miss = total(mass) - back
                part = np.c_[miss[:, 0], back[:, 0], miss[:, 1], back[:, 1]]
                np.testing.assert_allclose(part.sum(1), 1)
                parts.append(part)
            for clock, (short, long) in clocks.items():
                dist = np.c_[1 - short - long, short[:, None] * parts[0], long[:, None] * parts[1]]
                assert dist.min() > -1e-7
                np.testing.assert_allclose(dist.sum(1), 1)
                out[k + clock + tag] = dist
        print(k, flush=True)
    np.savez(store("mass"), **out)


if __name__ == "__main__":
    main()
