"""Direct distribution of T/CT numbers at the current site, five seconds ahead.

Development-only tidezone labels. Early endings and missing samples are
zero for both counts. The roster at the forecast caps the possible counts.
No player-level outcome, death condition, hazard score or previously fitted
forecast enters training. Each threshold is the next additional *count*,
not whether a ranked individual makes it. Ordered locations and movement
are deterministic covariates. Every indicator for continuation is scored
only on training counts at least as large as the previous threshold.

Estimate P(T)P(CT|T) and the reverse factorization. In a conditional fit,
the opposite count is a training response coordinate. At prediction time
enumerate every possible count 0..5 for it, with no access to observed
outcomes. Full averages the two complete joint distributions. Independent
multiplies the unconditional marginals. Cells indexed by 6*T + CT.

Compare against tidepace half only after fitting. Early is through
30 seconds, middle to 70 and late is after 70. Observed, early_end
and missing are mutually exclusive post-hoc slices of the same scores.
Missing is no recorded endpoint despite at least five seconds left.
A null endpoint represents no recorded local numbers, not evidence of
an empty site. Contribution is the slice's paired Brier gain multiplied
by its frequency in the split. The zero cell and remaining cells also
separate contributions to the 36-class Brier score. The control endpoint
means presence by neither side, CT only, T only or both, not actual
tactical control. Positive gains favor the direct model. Bootstrap
intervals resample series and events at fixed forecasts.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from commitjoint16 import data
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from strandfit16 import SPLITS
from tidepace16 import path as reference
from tideroster16 import CONTROL, DIRECTION, STACK
from tidezone16 import labels
from volleyfirst16 import folds


def path(split):
    return OUT / f"baydirect-{split}-local.npz"


def features(g):
    n = len(g["r"])
    with np.load(OUT / "edgeboard-local.npz") as z:
        np.testing.assert_array_equal(g["r"], z["r"])
        edge = z["state"].reshape(n, 10, 5, -1).max(2)

    def teams(v):
        return v.reshape(n, 2, 5)

    live = teams(g["live"])
    count = live.sum(2)
    site = teams(g["route"][:, 0])
    step = teams(g["step"][:, 0, -1])
    old = teams(g["step"][:, 0, 0])
    speed = teams(g["stride"][:, -1])
    aim = teams(g["align"][:, 0, :, 0])
    vel = teams(g["align"][:, 0, :, 3])
    hp = teams(g["health"])
    gear = teams(g["gear"])
    exposed = teams(edge[:, :, 10])
    # Travel ordering, not an outcome score.
    dist = site - 310 * step - 120 * vel - 75 * aim - 45 * old + 80 * (1 - hp) + 80 * exposed
    order = np.argsort(np.where(live, dist, np.inf), axis=2, kind="stable")
    row, side, k = np.where(np.arange(5) < count[:, :, None])
    slot = order[row, side, k]
    j = slot + 5 * side
    x = (dist - 900) / 330
    soft = expit(-x * 1.45) * live
    broad = expit(-x * 0.8) * live
    margin = soft.sum(2)
    q = soft[row, side, slot]
    close = (np.exp(-site / 1100) * live).sum(2)
    exact = ((site <= 900) & live).sum(2)
    pace = (step * live).sum(2) / count.clip(min=1)
    ahead = (step * broad).sum(2) / broad.sum(2).clip(min=1)
    c = teams(g["carrier"])
    focus = (c * np.exp(-site / 1400)).sum((1, 2))[row]

    def at(m):
        return m[row, side, slot]

    def own(m):
        return m[row, side]

    def opp(m):
        return m[row, 1 - side]

    def rank(p):
        idx = p.clip(0, 4)
        return soft[row, side, order[row, side, idx]]

    nxt = rank(k + 1) * (k < 4)
    prev = np.where(k > 0, rank(k - 1), 1)
    t = g["clock"][row] / 100
    total = own(count)
    x0 = at(x).clip(-3, 4)
    delta = (at(site) - 900) / 400
    inner = expit(-delta * 2)
    boundary = np.exp(-abs(delta))
    carry = at(c)
    last = total == k + 1
    push = at(step)
    heading = at(aim)
    rate = at(speed)
    risk = at(exposed)
    first = k == 0
    state = np.column_stack(
        [
            np.ones(len(k)),
            side,
            t,
            t**3,
            t > 0.9,
            t >= 1.05,
            g["confidence"][row],
            total / 5,
            opp(count) / 5,
            total == 1,
            opp(count) == 1,
            focus,
            c.any((1, 2))[row],
            carry,
            k / 4,
            first,
            k == 1,
            last,
            k >= 3,
            own(margin) / 3,
            opp(margin) / 3,
            own(exact) / 3,
            opp(exact) / 3,
            (own(margin) - k).clip(-2, 2),
            own(close) / 3,
            opp(close) / 3,
            own(pace),
            opp(pace),
            own(ahead),
            opp(ahead),
            at(hp),
            at(gear),
            x0,
            q,
            prev,
            nxt,
            prev - q,
            q - nxt,
            rank(k + 2) * (k < 3),
            q * (1 - q) * 4,
            inner,
            boundary,
            delta.clip(-2.5, 3),
            delta <= 0,
            expit(-2 * (delta + 1)),
            expit(-2 * (delta - 1)),
            np.exp(-g["route"][row, 1, j] / 1000),
            rate,
            push,
            at(old),
            heading,
            at(vel),
            g["step"][row, 1, -1, j],
            g["align"][row, 1, j, 0],
            push * rate,
            heading * rate,
            q * push,
            q * rate,
            q * risk,
            edge[row, j][:, [0, 3, 9, 10, 12, 13, 15, 16, 24]],
            np.minimum(g["signals"][row, 1, j], 2),
        ]
    )
    cross = np.column_stack(
        [
            q,
            prev,
            nxt,
            x0,
            inner,
            at(gear),
            risk,
            t,
            t**3,
            focus,
            first,
            last,
            own(pace),
            opp(pace),
            push,
            heading,
            rate,
            opp(margin) / 3,
        ]
    )
    X = np.c_[
        state,
        side[:, None] * cross,
        first[:, None] * np.c_[q, x0, prev, nxt, opp(count) / 5, total / 5, t**3, focus, risk, rate],
        last[:, None] * np.c_[q, total / 5, opp(count) / 5, risk, t**3],
    ]
    other = np.c_[
        np.ones(len(q)),
        side,
        first,
        last,
        opp(count) == 1,
        own(count) == 1,
        first * side,
        t**3,
        risk,
        opp(margin) / 3,
        focus,
        q,
    ]

    def interaction(h):
        diff = (h - opp(margin)).clip(-3, 3)
        absent = np.broadcast_to(h == 0, q.shape).astype(float)
        return np.c_[diff[:, None] * other, absent[:, None] * other]

    print("features", X.shape, flush=True)
    assert np.isfinite(X).all()
    return count, row, side, k, X, interaction


def train(x, y):
    penalty = np.eye(x.shape[1]) * 7
    penalty[0, 0] = 0.01
    weight = np.zeros(x.shape[1])
    for _ in range(14):
        v = expit(x @ weight)
        grad = x.T @ (v - y) + penalty @ weight
        curv = x.T @ (x * (v * (1 - v))[:, None]) + penalty
        step = np.linalg.solve(curv, grad)
        weight -= step
        if grad @ step < 1e-6:
            break
    assert np.isfinite(weight).all() and grad @ step < 0.01, grad @ step
    return weight


def solve(g, y):
    _, row, side, k, x, interaction = features(g)
    goal = y[row, side]
    conditional = interaction(y[row, 1 - side])
    extended = np.c_[x, conditional]
    n = len(load_forecasts()[0])
    tested = np.asarray([interaction(h) for h in range(6)], dtype="f")

    def refit(group):
        tr, te = group
        use = tr[row] & (goal >= k)
        z = (goal[use] > k[use]).astype(float)
        b = train(x[use], z)
        c = train(extended[use], z)
        selected = te[row]
        idx = np.flatnonzero(te)
        u, v, j = np.searchsorted(idx, row[selected]), side[selected], k[selected]
        probs = np.zeros((len(idx), 2, 5, 7))
        base = x[selected]
        probs[u, v, j, 0] = expit(base @ b)
        probs[u, v, j, 1:] = expit((base @ c[: len(b)])[:, None] + (tested[:, selected] @ c[len(b) :]).T)
        law = -np.diff(np.cumprod(probs, axis=2), axis=2, prepend=1.0, append=0.0)
        left = law[:, 0, :, 0, None] * law[:, 1, :, 1:].transpose(0, 2, 1)
        right = law[:, 1, None, :, 0] * law[:, 0, :, 1:]
        separate = law[:, 0, :, 0, None] * law[:, 1, None, :, 0]
        return idx, np.stack([left, right, separate], axis=1).reshape(-1, 3, 36)

    return n, refit


def main():
    d = development()[0]
    g, t = data()
    y = labels(g, t)[0].reshape(-1, 2, 5).sum(2)
    n, refit = solve(g, y)
    rows = []
    for s in SPLITS:
        use, groups = folds(d, g["r"], n, s)
        p = np.full((len(y), 3, 36), np.nan)
        with ThreadPoolExecutor(max_workers=3) as workers:
            for idx, prob in workers.map(refit, groups):
                assert np.isnan(p[idx]).all()
                p[idx] = prob
        assert np.array_equal(np.isfinite(p[:, 0, 0]), use)
        p = p[use]
        np.testing.assert_allclose(p.sum(2), 1, atol=1e-8)
        assert p.min() >= 0
        full = p[:, :2].mean(1)
        r = g["r"][use]
        val = y[use] @ [6, 1]
        with np.load(reference(s)) as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["y"], val)
            half = f["half"]
        tmp = path(s).with_suffix(".tmp.npz")
        np.savez(tmp, r=r, full=full)
        tmp.replace(path(s))
        truth = np.eye(36)[val]
        clock = g["clock"][use]
        frame = d.iloc[r].reset_index(drop=True)
        models = dict(half=half, full=full, independent=p[:, 2], T_first=p[:, 0], CT_first=p[:, 1])
        bands = dict(all=clock >= 0, early=clock <= 30, middle=(clock > 30) & (clock <= 70), late=clock > 70)
        observed = t["after"][use] >= 0
        missing = t["missing"][use]
        assert not (observed & missing).any()
        assert (val[~observed] == 0).all()
        bands.update(
            observed=observed,
            early_end=~observed & ~missing,
            missing=missing,
            recorded_early=observed & (clock <= 30),
            recorded_middle=observed & (clock > 30) & (clock <= 70),
            recorded_late=observed & (clock > 70),
        )
        print(s, len(r), "Brier", ((full - truth) ** 2).sum(1).mean(), flush=True)
        for task, F in dict(
            count=np.eye(36),
            side=DIRECTION,
            control=CONTROL,
            stack=STACK[:, None],
            zero=np.eye(36)[:, :1],
            other_cells=np.eye(36)[:, 1:],
        ).items():
            scores = {name: (((x - truth) @ F) ** 2).sum(1) for name, x in models.items()}
            for scope, mask in bands.items():
                for ref in models:
                    if not mask.any() or ref == "full" or (ref != "half" and (scope != "all" or task != "count")):
                        continue
                    base = scores[ref][mask]
                    new = scores["full"][mask]
                    w = np.full(len(base), 1 / len(base))
                    rows.append(
                        dict(
                            split=s,
                            task=task,
                            scope=scope,
                            ref=ref,
                            n=len(base),
                            base=base.mean(),
                            brier=new.mean(),
                            gain=(base - new).mean(),
                            contribution=(base - new).sum() / len(r),
                            zero_rate=truth[mask, 0].mean() if task == "count" else np.nan,
                            zero_direct=full[mask, 0].mean() if task == "count" else np.nan,
                            zero_ref=models[ref][mask, 0].mean() if task == "count" else np.nan,
                            **compare(frame[mask], base - new, w),
                        )
                    )

    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "baydirect.csv", index=False, float_format="%.9f")
    print(
        tab.loc[
            (tab.scope == "all") & (tab.task == "count"),
            ["split", "ref", "base", "brier", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
