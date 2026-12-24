"""Which defender remains alive one second before a detonation? Development labels only."""

import numpy as np
from crocoiteeuclasenorthfield16 import rotate
from crocoiteeuclasenorthnet16 import SPLITS, panel
from crocoiteeuclaseorbitgear16 import OUT, north, store
from crocoiteeuclaseorbitnet16 import predict


def target(n, g):
    with np.load(OUT / "fuseblast-local.npz") as a:
        events = a["blasts"]
        blast = events[events[:, 1] == 2624, 0]
        m = (a["age"] == 40) & np.isin(a["r"], blast)
        r = a["r"][m]
        hp = a["x"][m, -1, 5:, 3] > 0
    assert len(np.unique(r)) == len(blast) == len(r)
    lookup = np.zeros((1 + max(n["r"].max(), r.max()), 5), bool)
    lookup[r] = hp
    y = lookup[n["r"]] & g["blast"][:, None]
    np.testing.assert_array_equal(y.any(1), g["blast"])
    assert not (y & ~n["live"][:, 5:]).any()
    return y


def features(n, g, fields, i, j):
    live = n["live"][:, 5:]
    alt = rotate(n["live"])[i, j + 5] - 5
    now, pre = [np.exp(-n["dist"][:, h, 5:, :, 0] / 1100) * live[:, :, None] for h in [1, 0]]

    def repeat(v):
        return np.repeat(v[:, None, :], 2, axis=1)

    def personal(j):
        return repeat(np.c_[n["state"][i, j + 5], g["kit"][i, j], g["gren"][i, j + 5].sum(1)])

    def path(j):
        reach = now[i, j]
        nearest = now[i].max(1)
        delta = reach - pre[i, j]
        return np.stack([reach, reach**2, reach - nearest, delta], 2)

    def cat(*args):
        return np.concatenate(args, 2)

    def pressure(j):
        raw = n["ray"][i, j + 5, :, :, :5]
        gaze = n["cone"][i, j + 5, :, :, :5]
        clear = (1 - n["remain"][i, :5] / 2).clip(0, 1)
        risk = raw * gaze * clear[:, None, None, :]
        return np.stack([raw.any(3).mean(2), risk.max(3).mean(2)], 2)

    def cue(j):
        return repeat(n["act"][i, j + 5])

    stock = fields["stock"][i]
    role = fields["role"][i]
    gear = personal(j)
    own = cat(role, gear, path(j))
    block = cat(own, pressure(j))
    return dict(
        stock=stock,
        role=role,
        personal=cat(role, gear),
        path=own,
        wrong=cat(role, gear, path(alt)),
        swap=cat(role, personal(alt), path(j)),
        pressure=block,
        cue=cat(block, cue(j)),
        fake=cat(block, cue(alt)),
        late=cat(block, cue(j)[:, :, 4:]),
    )


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(north("nav")) as a, np.load(store("gear")) as h, np.load(store("field")) as f:
        n = dict(a)
        g = dict(h)
        y = target(n, g)
        i, j = np.where(n["live"][:, 5:])
        fields = features(n, g, dict(f), i, j)
    out = dict(i=i, j=j, y=y[i, j])
    print(len(i), y.sum(), g["blast"].sum())
    with np.load(north("net")) as dest:
        for split in SPLITS:
            k = split + "_"
            tr = b[k + "tr"][:, q[i]]
            te = b[k + "te"][:, q[i]].argmax(0)
            w = dest[k + "guard"][i, 2]
            weights = np.c_[w, 1 - w]
            for name, x in fields.items():
                for tag, mask in (("plant", plant[i] <= 768), ("blast", g["blast"][i])):
                    p, raw = predict(x, out["y"], keep[i] & mask, tr, te, site[i], weights, 120)
                    out[k + tag + "_" + name] = p
                print(split, name)
    np.savez(store("survive"), **out)


if __name__ == "__main__":
    main()
