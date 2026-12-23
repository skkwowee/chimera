"""Refit the continuation model with cover and utility transitions. Return probabilities by half-second bin."""

import numpy as np
from crocoiteeuclasexylemdata16 import G, V, load, order, path, rotate
from crocoiteeuclasexylemnet16 import SPLITS
from crocoiteeuclasezephyrnet16 import store
from scipy.special import expit


def design(b, f, row, col, tag):
    v, g = V[col], G[col]
    alive = b["alive"]
    team = alive.reshape(-1, 2, 5).sum(2)
    losing = team[row, v // 5]
    winning = team[row, g // 5]
    h = "0_" if tag == "stale" else "32_"
    rot = rotate(alive)
    source = (v * 5 + rot[row, g] % 5) if tag == "wrong" else col

    def get(k):
        return f[h + k][row, source]

    x = get("slots")
    base = np.c_[np.ones(len(row)), losing / 5, winning / 5, v == b["killer"][row], g == b["killer"][row], v < 5]
    if tag == "roster":
        return base
    ray = get("range")
    aim = get("aim")
    lead = get("lead")
    direct = np.c_[base, x[:, [3, 4, 5, 11, 12, 16, 17, 18, 24, 25]], ray[:, [0, 2, 4]], aim[:, :3], lead[:, :3]]
    if tag == "duel":
        return direct
    extra = np.c_[direct, get("aimhelp"), get("leadhelp")]
    if tag == "sound":
        extra = np.c_[extra, get("cue")[:, [0, 1, 4, 5, 8, 9, 12, 13]]]
    if tag in ("motion", "utility", "cover", "rotated", "complete"):
        extra = np.c_[extra, get("motion")]
    if tag in ("utility", "complete"):
        extra = np.c_[extra, get("utility"), get("flash"), get("recover")]
    if tag in ("cover", "complete"):
        extra = np.c_[extra, get("cover")]
    if tag == "rotated":
        fake = v * 5 + rot[row, g] % 5
        extra = np.c_[extra, f["32_cover"][row, fake]]
    return extra


def logitfit(x, y, penalty=15):
    ridge = np.eye(x.shape[1]) * penalty
    ridge[0, 0] = 0.1
    w = np.zeros(x.shape[1])
    for _ in range(20):
        p = expit(x @ w)
        g = x.T @ (p - y) + ridge @ w
        h = x.T @ (x * (p * (1 - p))[:, None]) + ridge
        step = np.linalg.solve(h, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    assert np.abs(step).max() < 1e-5
    return w


def branch(b, a, f, split, tag):
    victim, gun, times, two, tie = order(b)
    keep = a["32_valid"] & ~tie & a["y"].any(1)
    row, col = np.where(f["mask"])
    observed = f["y"][row, col] & keep[row]
    x = design(b, f, row, col, tag)
    team = b["alive"].reshape(-1, 2, 5).sum(2)
    can = team[row, V[col] // 5] > 1
    multi = team[row, G[col] // 5] > 1
    timed = np.zeros((len(row), 3))
    after = np.zeros((len(row), 3, 4))
    binid = ((times[:, 0] - 33) // 32).clip(0, 2)
    side = victim[:, 1] // 5 == gun[:, 0] // 5
    assert not (two[row] & observed & ~can).any()
    truth_y = np.c_[binid == 0, binid == 1, two, side, victim[:, 1] == gun[:, 0], gun[:, 1] == gun[:, 0]].astype(float)
    for train, test in zip(b[split + "_tr"], b[split + "_te"], strict=True):
        tr = np.flatnonzero(observed & train[row])
        te = np.flatnonzero(test[row])
        r = row[tr]
        y = truth_y[r]
        xt = x[tr]
        u = x[te]
        early = expit(u @ logitfit(xt, y[:, 0]))
        m = binid[r] > 0
        middle = expit(u @ logitfit(xt[m], y[m, 1]))
        timed[te] = np.c_[early, (1 - early) * middle, (1 - early) * (1 - middle)]
        # Only train second-event stages on the appropriate at-risk subset.
        xa = np.c_[xt, 2 * (binid[r] == 0), 2 * (binid[r] == 2)]
        masks = [can[tr], two[r], two[r] & side[r] & multi[tr], two[r] & ~side[r] & multi[tr]]
        w = np.stack([logitfit(xa[m], y[m, j + 2]) for j, m in enumerate(masks)], 1)
        pred = u @ w[:-2]
        for clock, offset in enumerate((2 * w[-2], 0, 2 * w[-1])):
            yes, back, reply, streak = expit(pred + offset).T
            yes *= can[te]
            reply[~multi[te]] = 1
            streak[~multi[te]] = 1
            after[te, clock] = (
                yes[:, None] * np.c_[back * reply, (1 - back) * streak, back * (1 - reply), (1 - back) * (1 - streak)]
            )
    np.testing.assert_allclose(timed.sum(1), 1)
    assert (after.sum(2) <= 1 + 1e-8).all()
    return timed, after


MODES = ("help", "motion", "utility", "cover", "rotated", "complete")


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("data")) as g:
        f = dict(g)
    out = {}
    for name in MODES:
        for split in SPLITS:
            t, z = branch(b, a, f, split, name)
            out[split + "_" + name + "_bins"] = z.astype("f")
            out[split + "_" + name + "_branch"] = (t[:, :, None] * z).sum(1).astype("f")
            print(name, split)
    np.savez(store("branch"), **out)


if __name__ == "__main__":
    main()
