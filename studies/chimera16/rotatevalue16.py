"""Do predicted defender shifts explain who reaches the site or wins?

Each of the five defenders has two possible movement labels within
two seconds. Learn a value for the realized joint subset on training
series only. Average all 32 values using the product of held individual
probabilities, an approximation tested on movement counts. A reversal
control rotates probabilities across living CTs and thus fixes each
snapshot's count distribution. Death within two seconds precludes a
positive movement label, so all conclusions are predictive.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from radarend16 import labels
from radarwin16 import OUT, development, folds, grid, load_forecasts, transfer
from rotatecall16 import anchors
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index

BITS = 1 << np.arange(5)
MOVE = (np.arange(32)[:, None] & BITS) > 0


def joints(v):
    p = np.where(MOVE[None], v[:, None, :], 1 - v[:, None, :]).prod(2)
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_allclose(p @ MOVE, v, atol=1e-8)
    return p


def player_data(d, h, n, r, split):
    use = (r >= n) == (split == "extra")
    idx = r[use]
    live = h[idx, -1, :, 5] > 0
    i, j = np.where(live[:, 5:])
    with np.load(OUT / f"rotateroute-{split}-local.npz") as z:
        np.testing.assert_array_equal((idx[i], j + 5), (z["r"], z["j"]))

        def table(k):
            out = np.zeros((len(idx), 5))
            out[i, j] = z[k]
            return out

        opts = {k: table(k) for k in ["move", "actual", "wrong", "squad", "lag", "no_steps", "no_fire", "no_sight"]}
        truth = table("y")
        far = table("far")
        start = table("start")
    peer = peer_index(live)[:, 5:] - 5
    opts["rotate"] = np.take_along_axis(opts["actual"], peer, axis=1)
    mass = {k: joints(a) for k, a in opts.items()}
    count = MOVE.sum(1)
    for number in range(6):
        np.testing.assert_allclose(mass["actual"][:, count == number].sum(1), mass["rotate"][:, count == number].sum(1))
    return use, truth.astype(int), far, start, mass


def dataset(d, h, n):
    r = anchors(h)
    raw, _, forms = grid(d, h)
    pos = np.searchsorted(raw, r)
    np.testing.assert_array_equal(raw[pos], r)
    base = forms["move"][pos, 0]
    alive = h[r, -1, 5:, 5] > 0
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, :5, 0].argmax(1)
    with np.load(OUT / "radargrid-local.npz") as z:
        dist = z["dist"][r, ..., 0]
    row = np.arange(len(r))
    target = dist[row, :, -1, c].argmin(1)
    to = dist[row, target, :, 5:]
    far = (to[:, -1] > dist[row, 1 - target, -1, 5:]) * alive
    start = np.linalg.norm(np.diff(h[r, -3:, 5:, :3], axis=1), axis=-1).sum(1) < 60
    slow = far & start
    speed = ((to[:, -3] - to[:, -1]) / 250).clip(-1, 1)
    close = np.exp(-to[:, -1] / 1000) * alive
    contact = dist[row, target, -1, c]
    obs = {
        "n": alive,
        "far": far,
        "slow": slow,
        "close": close,
        "speed": speed * alive,
        "health": h[r, -1, 5:, 5] * alive / 100,
    }
    history = np.column_stack([a.sum(1) for a in obs.values()])
    current = np.c_[base, history]
    branch = {k: v @ MOVE.T.astype(float) for k, v in obs.items()}
    b = branch["n"]
    effect = np.stack(
        [
            b,
            b >= 2,
            branch["far"],
            branch["slow"],
            branch["close"],
            branch["speed"],
            branch["health"],
            b * np.exp(-contact[:, None] / 1000),
        ],
        axis=2,
    )
    truth = np.zeros((len(r), 5), int)
    cache = {}
    for split in ("maps", "teams", "extra"):
        use, y, f, s, probs = player_data(d, h, n, r, split)
        np.testing.assert_array_equal(f, far[use])
        np.testing.assert_array_equal(s, alive[use] & start[use])
        if split == "teams":
            np.testing.assert_array_equal(truth[use], y)
        truth[use] = y
        cache[split] = (use, probs)
    return r, current, effect, truth, cache


def values(x, e, y, q, a, b):
    def fit(u, v):
        sc = StandardScaler().fit(u)
        model = LogisticRegression(C=0.03, solver="newton-cholesky", max_iter=100).fit(sc.transform(u), y[a])
        assert model.n_iter_.max() < 100
        beta = model.coef_[0] / sc.scale_
        return v @ beta[: v.shape[1]] + (model.intercept_[0] - sc.mean_ @ beta), beta[v.shape[1] :]

    base, _ = fit(x[a], x[b])
    offset, delta = fit(np.c_[x[a], e[np.flatnonzero(a), q[a]]], x[b])
    return expit(base), expit(offset[:, None] + e[b] @ delta)


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    r, x, e, z, cache = dataset(d, h, n)
    event, win = labels(d, r)
    q = z @ BITS
    assert (MOVE[q] == z).all()
    count = MOVE.sum(1)
    rows = []
    for split, (use, mass) in cache.items():
        idx = r[use]
        diff = setup(d, idx)
        sets = list(transfer(d, n) if split == "extra" else folds(d, split == "maps"))
        saved = {}
        tasks = dict(
            any=count[q] > 0,
            pair=count[q] >= 2,
            plant=event == 1,
            entry=(event == 1) | (event == 3),
            stop=event == 2,
            win=win,
        )
        for task, y in tasks.items():
            if task in ["any", "pair"]:
                pred = {k: p[:, count >= (1 if task == "any" else 2)].sum(1) for k, p in mass.items()}
            else:
                raw = np.full(len(r), np.nan)
                v = np.full((len(r), 32), np.nan)
                for _, name, tr, te in sets:
                    assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
                    assert not name or name not in set(d["map"].iloc[tr])
                    a, b = np.isin(r, tr), np.isin(r, te)
                    if not b.any():
                        continue
                    assert np.isnan(v[b]).all()
                    raw[b], v[b] = values(x, e, y, q, a, b)
                assert np.array_equal(np.isfinite(v).all(1), use)
                pred = {k: (p * v[use]).sum(1) for k, p in mass.items()}
                pred["direct"] = raw[use]
            loss = {k: (y[use] - p) ** 2 for k, p in pred.items()}
            for key, p in pred.items():
                saved[task + "_" + key] = p
                row = dict(
                    split=split,
                    task=task,
                    model=key,
                    n=len(idx),
                    brier=loss[key].mean(),
                    rate=y[use].mean(),
                    forecast=p.mean(),
                )
                for base in ["direct", "move", "squad", "wrong", "rotate", "actual"]:
                    if base in pred:
                        row.update({base + "_" + k: v for k, v in diff(loss[base] - loss[key]).items()})
                rows.append(row)
        np.savez_compressed(OUT / f"rotatevalue-{split}-local.npz", r=idx, **saved)
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "rotatevalue.csv", index=False)
    print(out.query("split=='maps' and model=='actual'").iloc[:, :18].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
