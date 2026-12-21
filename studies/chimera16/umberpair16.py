"""Estimate the value of a teammate pair's next eight seconds.

One quiet pair per eligible development pause, prioritized by recent
step proxy counts and then short distance. No activity within one
second is required for the four later states. Early activity stays in
the denominator as a fifth state. Cross the five with losing 0, 1 or
2 members before +8s. Future actions are outcomes. Forecasts never
condition on the observed branch. 'diagnostic' reveals it only to
measure how informative the realized behavior is in hindsight.

Use standard preplant spectator state, both living team sizes, and
current and recent pair pose, movement, readiness and step cues. Fit
a direct winner model or logistic win conditional on branch. Marginalize
over ridge forecasts with negative masses clipped and renormalized.
All models are refit inside each training mask with equal round weight.
Compare the action identity with the death count and their combination.
"""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from keelearly16 import solve
from passagegrid16 import read
from scipy.special import expit
from shoalscore16 import checks
from tarnview16 import inputs


def build():
    d, h = development()[:2]
    t, raw, forms, _ = inputs(d, h)
    q = np.flatnonzero(t["both_quiet"])
    row = t["r"]
    score = t["ibins"] + t["jbins"]
    order = q[np.lexsort((t["j"][q], t["i"][q], t["gap"][q], -score[q], row[q]))]
    r, ix = np.unique(row[order], return_index=True)
    ix = order[ix]
    state = read()
    u = np.searchsorted(state["r"], r)
    np.testing.assert_array_equal(state["r"][u], r)
    with np.load(OUT / "umberview-local.npz") as f:
        for k in ("r", "i", "j"):
            np.testing.assert_array_equal(t[k], f[k])
        live = f["earliest"][ix] >= 64
        joint = (f["ipress"][ix] <= 512).astype(int) + (f["jpress"][ix] <= 512)
        link = f["linked_tick"][ix] <= 512
        action = np.where(live, 1 + joint + link, 0)
        dead = (f["idead"][ix] <= 512).astype(int) + (f["jdead"][ix] <= 512)
        assert (joint[link] == 2).all()
    a = np.eye(5)[action]
    b = np.eye(3)[dead]
    mix = np.eye(15)[3 * action + dead]
    first = t["i"][ix] < 5
    side = 2.0 * first - 1
    frame = d.iloc[r].reset_index(drop=True)
    seq = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    weight = 1 / np.bincount(seq)[seq]
    obs = raw[ix][:, forms["sound"]]
    context = state["base"][u]
    assert np.isfinite(context).all() and np.isfinite(obs).all()
    x = np.c_[context, obs[:, 1:], obs[:, 1:] * side[:, None]].astype("f")
    # Signed features let the same response transfer across factions.
    marks = {}
    for k, p in [("action", a), ("loss", b), ("cross", mix)]:
        block = np.c_[p, p * side[:, None]]
        if k == "cross":
            block = np.c_[block, marks["action"], marks["loss"]]
        marks[k] = block
    return frame, u, r, x, marks, dict(action=a, loss=b, cross=mix), weight, side


def run(split):
    d, u, r, x, marks, truth, w, side = build()
    y = d.win.to_numpy().astype(float)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"][u])
        train = f[split + "_train"][:, u]
        test = f[split + "_test"][:, u]
    use = test.any(0)
    assert test.sum(0).max() == 1
    forecasts = {k: np.zeros(len(d)) for k in ("direct", *marks)}
    diag = {k: np.zeros(len(d)) for k in marks}
    mix = np.zeros_like(truth["cross"])
    for i, (a, b) in enumerate(zip(train, test, strict=True)):
        if not b.any():
            continue
        wt = w[a] / w[a].mean()
        center = x[a].mean(0)
        scale = x[a].std(0).clip(min=0.25)
        v = ((x - center) / scale).clip(-4, 4)
        v0 = np.c_[np.ones(len(d)), v]
        den = v0[a].T * wt
        ridge = np.eye(v0.shape[1]) * 150
        ridge[0, 0] = 0
        theta = np.linalg.solve(den @ v0[a] + ridge, den @ truth["cross"][a])
        p = (v0[b] @ theta).clip(min=0)
        p /= p.sum(1, keepdims=True)
        mix[b] = p
        freq = p.reshape(-1, 5, 3)
        probs = dict(action=freq.sum(2), loss=freq.sum(1), cross=p)
        full = solve(v[a], y[a], wt, 170)
        raw = v[b] @ full[:-1] + full[-1]
        forecasts["direct"][b] = expit(raw)
        sign = side[b]

        def block(k, sign=sign):
            eye = np.eye(k)[None]
            return np.concatenate([np.broadcast_to(eye, (len(sign), k, k)), sign[:, None, None] * eye], 2)

        for k, obs in marks.items():
            fit = solve(np.c_[v[a], 3 * obs[a]], y[a], wt, 170)
            eta = v[b] @ fit[: v.shape[1]] + fit[-1]
            price = 3 * fit[v.shape[1] : -1]
            future = block(truth[k].shape[1])
            if k == "cross":
                future = np.concatenate([future, np.repeat(block(5), 3, 1), np.tile(block(3), (1, 5, 1))], 2)
            # No held outcomes determine the hypothetical branch grid.
            given = expit(eta[:, None] + future @ price)
            forecasts[k][b] = (given * probs[k]).sum(1)
            diag[k][b] = expit(eta + obs[b] @ price)
            np.testing.assert_allclose((given * truth[k][b]).sum(1), diag[k][b], atol=1e-7)
        if i % 20 == 0:
            print(split, i, flush=True)
    tests = [("direct", k) for k in marks] + [("loss", "cross"), ("action", "cross")]
    rows = []
    for policy in ("review", "clock"):
        for mode, book in [("forecast", forecasts), ("diagnostic", dict(direct=forecasts["direct"], **diag))]:
            checks(rows, split, d, mode, {k: dict(win=(p - y) ** 2) for k, p in book.items()}, tests, use, policy)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"umberpair-{split}.csv", index=False, float_format="%.10f")
    np.savez(
        OUT / f"umberpair-{split}-local.npz", r=r[use], joint=mix[use], **{k: p[use] for k, p in forecasts.items()}
    )
    print(out.iloc[:5, :14].round(6).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    opts = parser.parse_args()
    if opts.split:
        run(opts.split)
        return
    df = pd.concat([pd.read_csv(OUT / f"umberpair-{s}.csv") for s in SPLITS], ignore_index=True)
    df.to_csv(OUT / "umberpair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
