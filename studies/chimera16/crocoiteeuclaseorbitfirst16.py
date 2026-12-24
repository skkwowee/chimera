"""Contrast first CT on defuse with a CT still alive just before detonation."""

import numpy as np
from crocoiteeuclaseorbitsurvive16 import OUT, SPLITS, features, north, panel, predict, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with (
        np.load(store("survive")) as u,
        np.load(north("nav")) as a,
        np.load(store("gear")) as h,
        np.load(store("field")) as f,
    ):
        n = dict(a)
        g = dict(h)
        i, j = u["i"], u["j"]
        fields = features(n, g, dict(f), i, j)
    with np.load(OUT / "fuseclock-local.npz") as a:
        ct = np.full(len(d), -1)
        ct[a["r"]] = a["ct"]
    first = (ct[n["r"][i]] == j + 5) & g["touch"][i]
    assert first.sum() == g["touch"].sum()
    out = dict(first=first)
    dist = n["dist"][i, 1, j + 5]
    x = fields["personal"]
    motion = fields["path"][:, :, -1:]
    kit = g["kit"][i, j]
    one = np.broadcast_to(kit[:, None, None], (len(i), 2, 1))
    reach = np.exp(-dist[:, :, 0:1] / 1100)
    fields["static"] = fields["path"][:, :, :-1]
    fields["velocity"] = np.concatenate([x, motion], 2)
    fields["near"] = np.concatenate([fields["role"], reach], 2)
    fields["holder"] = np.concatenate([fields["near"], one], 2)
    fields["interact"] = np.concatenate([fields["path"], one * reach], 2)
    with np.load(north("net")) as dest:
        for split in SPLITS:
            k = split + "_"
            tr = b[k + "tr"][:, q[i]]
            te = b[k + "te"][:, q[i]].argmax(0)
            w = dest[k + "guard"][i, 2]
            weights = np.c_[w, 1 - w]
            out[k + "nav"] = (weights * dist[:, :, 0]).sum(1)
            out[k + "line"] = (weights * dist[:, :, 1]).sum(1)
            for name, x in fields.items():
                p, _ = predict(x, first, g["touch"][i] & keep[i], tr, te, site[i], weights, 120)
                denom = np.bincount(i, weights=p, minlength=len(q))
                out[k + name] = p / denom[i]
                print(split, name)
    np.savez(store("first"), **out)


if __name__ == "__main__":
    main()
