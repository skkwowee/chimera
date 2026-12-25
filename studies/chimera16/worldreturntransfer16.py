"""Share return-death risk across observed and anticipated gun kills. Development only."""

import numpy as np
from scipy.special import expit
from worldbroad16 import OUT, development, fit
from worldpoolthird16 import main as run


def source_labels(t, delta, src, shooter):
    d = development()[0]
    ids = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[t["r"]]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    lethal = np.zeros(len(src), bool)
    for l, k in enumerate(src):
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, _ = log[lo:hi].T
        dt = stamp - t["tick"][k] - delta[k]
        legal = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (kind == 1) & (gun == 1) & (dt > 0) & (dt <= 128)
        if legal.any():
            sel = np.flatnonzero(legal & (dt == dt[legal].min()))
            lethal[l] = len(sel) == 1 and b[sel[0]] == shooter[l]
    return lethal


def transfer(
    split,
    meta,
    g,
    eligible,
    t,
    delta,
    row,
    p,
    q,
    alive,
    second,
    late,
    possible,
    actual,
    quick,
    slow,
    base,
    detail,
    swap,
    assess,
    total,
    x,
    z,
    role,
    dead,
    w,
    fold,
    others,
    idx,
    audit=None,
):
    repeat = np.flatnonzero(role[:, 0])
    src, ii = np.unique(row[repeat], return_index=True)
    j = repeat[ii]
    assert np.isin(np.flatnonzero(eligible), src).all()
    assert not w[fold[eligible], np.flatnonzero(eligible)].any()
    lethal = source_labels(t, delta, src, p[j])
    # Restore the opponent excluded by the hypothetical reply.
    reverse = idx[src, q[j], p[j]]
    assert (reverse >= 0).all()
    missing = np.c_[x[j, -16], z[j, 2], z[j, 3], z[j, 1], z[reverse, 10], z[reverse, 4:6].any(1)]
    source = np.c_[base[j, :3], detail[j, :4], detail[j, 4:] + missing]
    source[:, 1] += 1
    target = np.c_[base[:, :3], detail]
    if audit is not None:
        return audit(source, target, lethal, src, row, possible, w, fold, swap, assess)
    observed = np.flatnonzero(second & possible)

    def predict(name, strength, local=True):
        mat = np.vstack((target[observed], source))
        train = np.r_[row[observed], src]
        weights = w[:, train].copy().astype(float)
        weights[:, : len(observed)] *= local
        weights[:, len(observed) :] *= strength
        coef = fit(mat, np.r_[actual[observed], lethal], np.arange(len(train)), weights, True, pen=30)
        risk = expit((target * coef[fold[row]]).sum(1)) * possible
        assess(name, risk, risk)
        return risk

    predict("local", 0)
    predict("source", 1, False)
    predict("weak", 0.25)
    risk = predict("pooled", 1)
    assess("rotated", risk[swap], risk[swap])
    use = eligible[src]
    print(split, "source", use.sum(), lethal[use].sum(), "trainable", w[:, src].any(0).sum(), flush=True)
    return [("pooled", k) for k in ["full", "base", "local", "source", "rotated", "weak"]]


if __name__ == "__main__":
    run(prefix="worldreturntransfer16", transfer=transfer)
