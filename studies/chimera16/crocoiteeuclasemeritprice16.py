"""Learn how the particular player removed changes a fold-local outcome forecast."""

import numpy as np
from crocoiteeuclaseknellprice16 import SPLITS, A, B, design, drift, fit, ledger, load, load_data, markers
from crocoiteeuclaselumenrisk16 import V, fields, raw, rotate
from crocoiteeuclasemeritfactor16 import lumen, store
from scipy.special import expit


def inputs(b, z, c, q):
    count = ledger(b, z)
    i, j, x, opt = markers(b, z, c, 192, count)
    i = np.searchsorted(q, i)
    lm = np.zeros((len(q), 10), bool)
    lm[i, j] = True
    act = np.zeros((len(q), 10, 8))
    act[i, j] = opt["all"][:, ::3]
    with np.load(lumen("snap")) as f:
        s = raw(f, "all", 0)
    u = fields(s, lm, act)
    hp, gear, armor = x[:, 3:6].T
    kit = np.zeros((len(q), 10, 5))
    kit[i, j] = np.c_[hp, gear, armor, gear * hp, gear > 0.7]
    r = np.arange(len(q))[:, None]
    ally = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    dist = np.linalg.norm(s["xyz"][:, None] - s["xyz"][:, :, None], axis=3)
    near = (np.exp(-dist / 750) * ally * lm[:, None] * ~np.eye(10, dtype=bool)).max(2)
    role = np.concatenate(
        [u["aim"][:, :, 2:], u["ready"][:, :, :2], u["ally"][:, :, :2], near[:, :, None], act[:, :, [4, 5, 6, 7]]], 2
    )
    k = lm.reshape(len(q), 2, 5).sum(2).repeat(5, axis=1)

    def center(a):
        a = a * lm[:, :, None]
        mean = a.reshape(len(q), 2, 5, -1).sum(2).repeat(5, axis=1) / k[:, :, None].clip(1)
        return (a - mean) * lm[:, :, None]

    resource = center(kit)
    pressure = center(role)
    total = np.concatenate([resource, pressure], 2)
    perm = rotate(lm)
    return dict(stock=resource, wrong=resource[r, perm], pressure=pressure, all=total, fake=total[r, perm])


def main():
    b, z, d, _ = load()
    f, designs = load_data()
    with np.load(store("factor")) as a:
        q, sets = a["q"], a["sets"]
    with np.load(drift("clock")) as a:
        c = dict(a)
    x, p = next((x, p) for tag, x, p in design(b, z, *designs["flags"], c) if tag == "joint")
    # The last feature indicates a reply and cannot be recovered from a victim set.
    loss = sets.reshape(-1, 2, 5).sum(2)
    index = ((loss[:, 0, None] == A) & (loss[:, 1, None] == B)).argmax(1)
    np.testing.assert_array_equal(A[index], loss[:, 0])
    np.testing.assert_array_equal(B[index], loss[:, 1])
    block = p[q][:, index, :-1]
    killed = (f["y"][q].astype(int) + f["follow"][q]) @ np.eye(10)[V]
    actual = (sets == killed[:, None]).all(2).argmax(1)
    keep = f["keep"][q]
    np.testing.assert_array_equal(sets[actual[keep]], killed[keep])
    signs = np.repeat([-1.0, 1.0], 5)
    inputs1 = inputs(b, z, c, q)
    out = {"actual": actual}
    for tag in ("flat", *inputs1):
        a = block
        if tag != "flat":
            specific = (sets * signs) @ inputs1[tag]
            a = np.concatenate([block, specific], 2)
        train = np.c_[x[q], a[np.arange(len(q)), actual]]
        for split in SPLITS:
            tr = b[split + "_tr"][:, q] & keep
            w = fit(train, b["win"][q], tr, 120)[b[split + "_te"][:, q].argmax(0)]
            offset = w[:, 0] + (w[:, 1 : 1 + x.shape[1]] * x[q]).sum(1)
            out[split + "_" + tag] = expit(offset[:, None] + np.einsum("ijk,ik->ij", a, w[:, 1 + x.shape[1] :]))
        print(tag)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
