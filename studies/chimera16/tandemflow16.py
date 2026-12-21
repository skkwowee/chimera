"""Joint checkpoint attrition from the five-second exchange and C4 state.

Factor the distribution in either order with two shared continuation
ratio logits. First estimate a team's additional loss count, then its
opponent's count conditional on the first. Average the orderings.
A team at risk of its kth loss must have more than k living players
to start with. One control multiplies the same final marginal counts,
another multiplies the independent counts within each path.
All held forecasts integrate over the model's paths. No true path is
selected until scoring. Use only development examples throughout.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from breachgrid16 import grid
from commitjoint16 import fitlog
from history16 import OUT, development, load_forecasts
from replymix16 import load
from scipy.special import expit
from tandemgrid16 import GUN, MIN, MODE, ST, actual
from volleyfirst16 import folds

STEP = np.arange(4)
SUM = np.arange(5)


def factors():
    i, s = np.indices((48, 2))
    own = GUN[i, s]
    foe = GUN[i, 1 - s]
    early = ST[i] == 3
    plant = MODE[i]
    return np.stack(
        [
            3 * plant,
            plant * s * 3,
            ST[i] == 1,
            ST[i] == 2,
            3 * early,
            early * s,
            own,
            foe,
            own * early * 2,
            foe * early * 2,
            own * plant,
            foe * plant,
            own * foe,
            own == 2,
            foe == 2,
        ],
        axis=2,
    )


PATH = factors()


def risk(n, loss, valid, state):
    extra = loss - MIN[state]
    room = n - MIN[state]
    i, s, k = np.where(valid[:, None, None] & (extra[:, :, None] >= STEP) & (room[:, :, None] > STEP + 1))
    return i, s, room[i, s], k, extra[i, 1 - s], extra[i, s] > k


def effect(room, k):
    # k losses already incurred beyond guaranteed casualties.
    return np.stack([k, k > 0, k > 1, k > 2, room - k == 2, room - k == 3], axis=-1)


def relation(k, b):
    return np.stack([b, b > 0, b > 1, b > 2, b > k, b == k, (k > 0) * (b > 0), b * k], axis=-1)


def fit(x, y, part, a, cond):
    i, s, room, step, other, out = part
    use = a[i]
    z = np.c_[x[i[use], s[use]], PATH[y[i[use]], s[use]], effect(room[use], step[use])]
    if cond:
        z = np.c_[z, relation(step[use], other[use])]
    return fitlog(z, out[use], 0.08)


def linear(model, x):
    v = model.coef_[0]
    k = x.shape[2]
    j = k + PATH.shape[2]
    return x @ v[:k] + model.intercept_[0], PATH @ v[k:j], v[j : j + 6], v[j + 6 :]


def decode(f, rows, path, room, cond):
    base, offset, beta, last = f
    score = base[rows] + offset[path]
    avail = room[:, :, None]
    k = STEP[None, None]
    table = effect(np.broadcast_to(np.arange(6)[:, None], (6, 4)), np.broadcast_to(STEP, (6, 4))) @ beta
    logits = score[:, :, None] + table[room]
    mask = avail > k + 1
    if cond:
        i, j = np.indices((5, 4))
        shift = relation(j, i) @ last
        logits = logits[:, :, None, :] + shift
        mask = mask[:, :, None, :]
    hazard = expit(logits) * mask
    prob = np.cumprod(hazard, axis=-1)
    return -np.diff(prob, axis=-1, prepend=1.0, append=0.0)


def product(p):
    return p.sum(2)[:, :, None] * p.sum(1)[:, None]


def evaluate(n, q, a, b, direct=False):
    # only paths with positive unconditional probability
    rows, path = np.where(q > 0)
    floor = MIN[path]
    room = n[rows] - floor
    assert (room >= 1).all()
    first = decode(a, rows, path, room, False)
    second = decode(b, rows, path, room, True)
    one = first[:, 0, :, None] * second[:, 1]
    two = first[:, 1, None, :] * second[:, 0].transpose(0, 2, 1)
    pair = (one + two) * 0.5
    joint = q[rows, path, None, None]

    def merge(v):
        out = np.zeros((len(n), 2, 36))
        for code in np.unique(path):
            ix = path == code
            t, ct = MIN[code]
            col = (t + SUM[:, None]) * 6 + ct + SUM
            ok = (t + SUM[:, None] < 5) & (ct + SUM < 5)
            out[rows[ix, None], MODE[code], col[ok]] += (v[ix] * joint[ix])[:, ok]
        np.testing.assert_allclose(out.sum(2), q.reshape(len(n), 2, 24).sum(2), atol=1e-7)
        return out

    if direct:
        return dict(direct=merge(pair))
    return dict(
        full=merge(pair),
        separate=merge(first[:, 0, :, None] * first[:, 1, None, :]),
        conditional=merge(product(pair)),
        t_first=merge(one),
    )


def run(d, n, z, b, x, split, kind):
    r = z["r"]
    use, fold = folds(d, r, n, split)
    idx = r[use]
    info = load("tandemgrid", split, idx)
    p = info["full"]
    direct = kind == "direct"
    state = actual(b, z)
    if direct:
        state = z["plant"].astype(int) * 24
        total = p.reshape(len(idx), 2, 24).sum(2)
        p = np.zeros_like(p)
        p[:, [0, 24]] = total
    now = group(z["before"])
    loss = now - group(z["alive"])
    part = risk(now, loss, z["valid"], state)
    result = {}
    for it, (a, v) in enumerate(fold):
        loc = v[use]
        one, two = [linear(fit(x, state, part, a, c), x[v]) for c in [False, True]]
        pred = evaluate(now[v], p[loc], one, two, direct)
        for k, val in pred.items():
            if k not in result:
                result[k] = np.zeros((len(idx), 2, 36))
            result[k][loc] = val
        if it % 20 == 0:
            print(split, it, flush=True)
    if not direct:
        # Break correlation between sides conditional on endpoint alone.
        raw = result["full"].reshape(-1, 2, 6, 6)
        total = raw.sum((2, 3))
        m = raw.sum(3)[:, :, :, None] * raw.sum(2)[:, :, None, :]
        result["product"] = (m / total.clip(min=1e-20)[:, :, None, None]).reshape(-1, 2, 36)
    target = np.eye(36)[loss[:, 0] * 6 + loss[:, 1]]
    rows = []
    for k, out in result.items():
        for j, mode in enumerate(["live", "plant"]):
            sel = use & z["valid"] & (z["plant"] == j)
            prob = out[sel[use], j]
            assert (prob.sum(1) > 0).all()
            raw = prob / prob.sum(1, keepdims=True)
            y = target[sel]
            both = raw.reshape(-1, 6, 6)[:, 1:, 1:].sum((1, 2))
            rows.append(
                dict(
                    split=split,
                    scope=mode,
                    model=k,
                    n=sel.sum(),
                    brier=((raw - y) ** 2).sum(1).mean(),
                    zero=raw[:, 0].mean(),
                    both=both.mean(),
                    observed_zero=y[:, 0].mean(),
                    observed_both=(loss[sel].min(1) > 0).mean(),
                )
            )
    for out in result.values():
        np.testing.assert_allclose(out.sum((1, 2)) + info["term"].sum(1), 1, atol=1e-6)
    np.savez(
        OUT / f"{kind}-{split}-local.npz" if not direct else OUT / f"tandemdirect-{split}-local.npz", r=idx, **result
    )
    return rows


def main(kind="tandemflow"):
    d = development()[0]
    n = len(load_forecasts()[0])
    z = labels()
    b = grid()
    with np.load(OUT / "tandemgrid-local.npz") as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        np.testing.assert_array_equal(z["r"], b["r"])
        x = np.concatenate([f[k] for k in ["base", "view", "cues"]], axis=2)
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        rows += run(d, n, z, b, x, split, kind)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / ("tandemdirect.csv" if kind == "direct" else f"{kind}.csv"), index=False)
    print(df.query("split=='strict'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
