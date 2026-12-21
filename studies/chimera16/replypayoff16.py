"""How do forecast trades and second losses translate into round odds?

Learn win logits on each training fold given observed first-two state
and participants. Sum over the forecast mixture for held clocks. Test
diminishing squad size, elimination, objective proximity and isolation.
Wrong reassigns position and support within each living side. The direct
alternative fits the new aggregate features without hypothetical deaths.
The first kill can be preempted by other causes of death and a plant
can happen in the horizon, so even apparent elimination is a soft term.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data, fitlog
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from leanforce16 import models
from pressmatch16 import compare
from scipy.special import expit, logit
from volleyfirst16 import folds
from volleygrid16 import SECOND, read
from volleyjoint16 import STATE, encode
from volleyvalue16 import observed, participant

# T and CT casualties among the first two opposing gun deaths.
DEAD = np.array([[0, 0], [0, 1], [1, 0], [0, 2], [2, 0], [0, 2], [2, 0], [1, 1], [1, 1], [1, 1], [1, 1]])
FIRST = 1 + I // 5


def details(g, h):
    live = g["live"]
    n = len(live)
    r = g["r"]
    sizes = live.reshape(n, 2, 5).sum(2)
    left = (115 - g["clock"]).clip(0)
    late = np.exp(-left / 28)
    state = np.broadcast_to(sizes[:, None, :], (n, 11, 2))
    after = state - DEAD
    value = np.concatenate(
        [
            3 * np.broadcast_to(np.eye(11)[None, :, 1:], (n, 11, 10)),
            3 * (after == 0),
            (after == 1) & (state >= 2),
            DEAD / state,
            DEAD * late[:, None, None],
        ],
        axis=2,
    )
    value[:, 0, 10:] = 0
    position = h[r, -1, :, :3]
    distance = np.linalg.norm(position[:, :, None] - position[:, None], axis=3)
    friend = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    near = np.exp(-distance / 500) * live[:, None, :] * ~np.eye(10, dtype=bool)
    help = (near * friend).max(2)
    rival = (near * ~friend).max(2)
    focus = np.exp(-g["route"][:, 0] / 1200) * live
    quiet = np.exp(-g["route"][:, 1] / 1200) * live
    step = g["step"][:, 0, -1]
    spread = (focus - quiet) * g["confidence"][:, None]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        z = f["state"]
        aimed = (z[:, :, 2] * (0.1 + z[:, :, 9]) * z[:, :, 16]).reshape(n, 10, 5).max(2)
    raw = (
        np.stack(
            [
                focus,
                spread,
                spread * late[:, None],
                focus * step,
                help,
                rival,
                help * rival,
                aimed,
                aimed * help,
                g["carrier"] * late[:, None],
            ],
            axis=2,
        )
        * live[:, :, None]
    )

    def balance(x):
        return x[:, :5].sum(1) - x[:, 5:].sum(1)

    context = balance(raw)

    def add(k):
        return np.where(J >= 5, 1.0, -1.0)[None, :, None] * raw[np.arange(n)[:, None], k]

    base = participant(g)
    actual = np.concatenate([base, add(J)], axis=2)
    wrong = np.concatenate([base, add(g["peer"][:, J])], axis=2)
    np.testing.assert_allclose(
        balance(raw), balance(raw[np.arange(n)[:, None], g["peer"]] * live[:, :, None]), atol=1e-5
    )
    return value, context, base, actual, wrong


def integrate(x, y, state, outcome, damage, t, groups, use, none, single, two):
    state_terms = (state * outcome[:, :, None]).sum(1)
    train = np.c_[x, state_terms, observed(t, damage)]
    k = x.shape[1]
    j = k + state.shape[2]
    p = np.zeros(use.sum())
    for a, b in groups:
        m = fitlog(train[a], y[a])
        coef = m.coef_[0]
        base = x[b] @ coef[:k] + m.intercept_[0]
        value = state[b] @ coef[k:j]
        effect = damage[b] @ coef[j:]
        idx = np.flatnonzero(b[use])
        p[idx] = none[idx] * expit(base) + (single[idx] * expit(base[:, None] + value[:, FIRST] + effect)).sum(1)
        for start in range(0, len(idx), 320):
            sl = slice(start, start + 320)
            q = idx[sl]
            mat = base[sl, None, None] + value[sl][:, STATE] + effect[sl, :, None] + effect[sl][:, SECOND]
            p[q] += (two[q] * expit(mat)).sum((1, 2))
    assert ((p > 0) & (p < 1)).all()
    return p


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    t = read()
    r = t["r"]
    g, _ = data()
    pre, raw, book, _ = models(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    np.testing.assert_array_equal(r, g["r"])
    x = np.c_[raw[r], book["count"][r], book["skilled"][r, 0]]
    y = d.win.to_numpy()[r]
    outcome = encode(t)[0]
    state, context, base, actual, wrong = details(g, h)
    wide = np.c_[x, context]
    formless = dict(
        named=(x, state[:, :, :10], base),
        numbers=(x, state, base),
        space=(wide, state, actual),
        wrong=(wide, state, wrong),
        field=(wide, state, base),
    )
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, len(dev), split)
        with np.load(OUT / f"replymix-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            none, single, two = f["full"][:, 0], f["single"], f["two"]
        with np.load(OUT / f"reticlevalue-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            pred = {k: f[k] for k in ["state", "direct", "support", "full"]}
        with np.load(OUT / f"triggerjoint-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            pred["trigger"] = f["pooled_win"]
        plain = np.zeros(use.sum())
        for a, b in groups:
            plain[b[use]] = fitlog(wide[a], y[a]).predict_proba(wide[b])[:, 1]
        pred["plain"] = plain
        for name, (inputs, values, impact) in formless.items():
            pred[name] = integrate(inputs, y, values, outcome, impact, t, groups, use, none, single, two)
            print(split, name, flush=True)
        np.savez(OUT / f"replypayoff-{split}-local.npz", r=r[use], **pred)
        contrasts = (
            [("space", key) for key in pred if key != "space"]
            + [("named", key) for key in ["trigger", "full", "direct", "support", "state"]]
            + [("numbers", "named"), ("field", "numbers"), ("field", "plain"), ("plain", "state")]
        )
        frame = d.iloc[r[use]]
        w = weights(frame)
        for k, ref in contrasts:
            rows.append(
                dict(task="pre", split=split, model=k, ref=ref, **compare(frame, y[use], pred[ref], pred[k], w))
            )
        if split in ("maps", "teams"):
            with np.load(OUT / f"costvalue-{split}-benchmark-local.npz") as f:
                p = f["base"]
            variants = dict(state=p)
            idx = r[use]
            ok = (p[idx] > 0) & (p[idx] < 1)
            for k, q in pred.items():
                if k == "state":
                    continue
                copy = p.copy()
                copy[idx[ok]] = expit(logit(p[idx[ok]]) + 0.5 * (logit(q[ok]) - logit(pred["state"][ok])))
                variants[k] = copy
            for row in report(dev, split, variants, contrasts):
                rows.append(dict(task="all", **row))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replypayoff.csv", index=False)
    print(df.query("split=='strict'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
