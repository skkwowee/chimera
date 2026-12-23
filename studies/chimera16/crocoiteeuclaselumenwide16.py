"""Soft odds updates leave structural zeros untouched and permit engagement mass to change."""

import numpy as np
from crocoiteeuclasejoltwin16 import SIDE
from crocoiteeuclaselumenmass16 import SPLITS, store
from scipy.special import logit


def adjust(p, matrix, target, strength):
    base = p.sum(2) @ matrix
    change = logit(target.clip(0.0001, 0.9999)) - logit(base.clip(0.0001, 0.9999))
    delta = change.clip(-4, 4) @ matrix.T
    w = np.exp(strength * delta)
    w /= np.einsum("ij,ij->i", p.sum(2), w)[:, None]
    death = (p.sum(2) * w) @ matrix
    law = np.einsum("ij,ijk->ik", w, p)
    np.testing.assert_allclose(law.sum(1), 1, atol=1e-8)
    np.testing.assert_allclose(law @ SIDE, death[:, 5:].sum(1) - death[:, :5].sum(1), atol=1e-8)
    return law, death


def main():
    out = {}
    with (
        np.load(store("mass")) as a,
        np.load(store("risk")) as risk,
        np.load(store("tree")) as tree,
        np.load(store("net")) as net,
    ):
        q = a["q"]
        i = np.searchsorted(q, risk["row"])
        j = risk["slot"]
        matrix = a["matrix"]
        ix = np.searchsorted(q, tree["q"])
        use = q[ix] == tree["q"]
        ix = ix[use]
        slot = tree["i"][use]
        for split in SPLITS:
            k = split + "_"
            p = a[split]
            base = p.sum(2) @ matrix
            targets = {"base": base}
            for name in (
                "act_cap",
                "range_cap",
                "now_cap",
                "now_full",
                "wrong_full",
                "lag_full",
                "aim_full",
                "ready_full",
                "range_full",
            ):
                z = np.zeros_like(base)
                z[i, j] = risk[k + name]
                targets[name] = z
            for name in ("aim", "range", "lean", "wrong"):
                z = targets["now_cap"].copy()
                z[ix, tree["h"][use]] = net[k + name][slot, 0]
                z[ix, tree["g"][use]] = net[k + name][slot, 1]
                targets["mix" + name] = z
            for name, target in targets.items():
                for strength in (0.25, 0.5, 1.0) if name in ("mixaim", "now_cap", "now_full") else (0.5,):
                    key = k + name + str(int(100 * strength))
                    law, death = adjust(p, matrix, target, strength)
                    out[key + "_law"] = law
                    out[key + "_death"] = death
            print(split, len(ix), (targets["now_cap"].sum(1) > 2).sum())
    np.savez(store("wide"), **out)


if __name__ == "__main__":
    main()
