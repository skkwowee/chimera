"""Price exact casualty identity under a fixed 11-class sequence law."""

import numpy as np
from crocoiteeuclasearcroll16 import prior, sequence, timeline
from crocoiteeuclasebowlaw16 import SPLITS, C, I, J, load, observed, path, store
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclaseopalinerace16 import m, spread, table, truth
from crocoiteeuclasezephyrsequence16 import TAIL, anchor, file, integrate, local, old, refs, shift, variants, wake

B = np.eye(11)[C]


def blur(joint):
    support = (joint > 0).astype(float)
    smooth = support * ((joint @ B) / (support @ B).clip(1))[:, C]
    np.testing.assert_allclose(joint @ B, smooth @ B, atol=1e-10)
    return smooth


def resources(b, z, t):
    x = z["x"][b["s"], np.where(z["off"] == t)[0].item()]
    alive = b["alive"]
    v = x[:, :, 5:8] / np.array([100.0, 100.0, 4500.0])
    count = alive.reshape(-1, 2, 5).sum(2).clip(1)
    total = (v * alive[:, :, None]).reshape(-1, 2, 5, 3).sum(2)
    mean = total / count[:, :, None]
    centered = (v - np.repeat(mean, 5, axis=1)) * alive[:, :, None]
    return centered, total[:, 0] - total[:, 1]


def fit(b, split, keep, site, index, v, pre, joint, uniform, which="both"):
    truelabel = B[index, 1:]
    n = len(index)
    signed = v * np.where(np.arange(10) < 5, -1, 1)[None, :, None]
    signed = np.pad(signed, ((0, 0), (0, 1), (0, 0)))
    actual = signed[np.arange(n), I[index]] * (which != "second") + signed[np.arange(n), J[index]] * (which != "first")
    out = np.zeros((n, 4))
    for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
        use = tr & keep
        state, st = m.transform(b["state"], use)
        train = np.c_[state, 4 * site[use], pre[use], 4 * truelabel[use], 4 * actual[use]]
        w = m.logistic(train, b["win"][use], penalty=120)
        x = np.c_[st(b["state"][te]), 4 * site[te], pre[te]]
        k = x.shape[1]
        base = x @ w[:k]
        event = 4 * B[:, 1:] @ w[k : k + 10]
        slot = 4 * signed[te] @ w[k + 10 :]
        add = slot[:, I] * (which != "second") + slot[:, J] * (which != "first")
        p = m.expit(base[:, None] + event + add)
        out[te, 0] = (joint[te] * p).sum(1)
        out[te, 1] = (uniform[te] * p).sum(1)
        out[te, 2] = (joint[te] * m.expit(base[:, None] + event)).sum(1)
        out[te, 3] = p[np.arange(len(p)), index[te]]
    return out


def main():
    b, z, _, _ = load()
    label, t, valid = truth(b)
    index = observed(b)
    assert np.array_equal(C[index], label)
    site = spread()
    v, totals = resources(b, z, 32)
    past, _ = resources(b, z, 0)
    empty = v[:, :, :0]
    row = np.arange(len(b["win"]))[:, None]
    wrong = v[row, rotate(b["alive"])]
    out = {}
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        i, j = np.where(f["mask"])
    with (
        np.load(prior("branch")) as branch,
        np.load(prior("net")) as net,
        np.load(wake("duel")) as duel,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
        np.load(store("law")) as bank,
    ):
        for split in SPLITS:
            keep, risk, m0, _, health, _, _ = refs(
                b, a, split, 32, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            keep = keep & valid
            _, q = anchor(risk, duel, split)
            win = shift(health, integrate(m0, dict(variants(risk, q, a["live"]))["side"]), integrate(m0, risk), 1)
            price = table(b, split, label, keep)
            graph = timeline(net, split, a)
            ref = sequence(i, j, graph["clock"], branch[split + "_help_bins"])
            initial = (price * ref).sum(1)
            key = split + "_"
            joint = bank[key + "cue"]
            uniform = blur(joint)
            p = (price * (joint @ B)).sum(1)
            out[key + "base"] = shift(win, p, initial, 1)
            out[key + "raw"] = p
            for name, x in (
                ("zero", empty),
                ("hp", v[:, :, :1]),
                ("armor", v[:, :, 1:2]),
                ("gear", v[:, :, 2:]),
                ("kit", v),
                ("wrong", wrong),
                ("past", past),
                ("first", v),
                ("second", v),
            ):
                out[key + name] = fit(b, split, keep, site, index, x, totals * 2, joint, uniform, name)
            print(split, keep.sum())
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
