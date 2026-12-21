"""Rank 200 possible sets of two opposing pairs with no shared players.

Strict conditional logit fits see training clocks with four distinct
participants in the first two firearm kills. The two duels are unordered
and directions ignored. Score all clocks after integrating a separate
four-player event probability. Invalid choices receive zero probability.
"""

import numpy as np
import pandas as pd
from cascadepath16 import labels, score
from commitstrict16 import compare
from edgepick16 import pool, read, sides
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from leanwarn16 import first
from scipy.optimize import minimize
from scipy.special import softmax

i, j = np.triu_indices(25, 1)
ok = (i // 5 != j // 5) & (i % 5 != j % 5)
A, B = i[ok], j[ok]
M = np.eye(25, dtype="f")[A] + np.eye(25, dtype="f")[B]


def fit(x, v, target):
    n = len(x)
    flat = x.reshape(n * 25, -1)
    true = (target.astype("f") @ M).ravel() @ flat

    def objective(beta):
        score = (flat @ beta.astype("f")).reshape(n, 25).astype(float)
        logits = score[:, A] + score[:, B]
        logits[~v] = -np.inf
        best = logits.max(1)
        prob = np.exp(logits - best[:, None])
        total = prob.sum(1)
        val = (best + np.log(total)).sum() - true @ beta + beta @ beta
        grad = (((prob / total[:, None]).astype("f") @ M).ravel() @ flat).astype(float) - true + 2 * beta
        return val / n, grad / n

    res = minimize(
        objective, np.zeros(x.shape[2]), method="L-BFGS-B", jac=True, options=dict(maxiter=100, gtol=2e-5, ftol=1e-9)
    )
    assert abs(res.jac).max() < 0.0005
    return res.x


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    z, _ = read()
    r = z["r"]
    y, t = labels(d, h, r)
    member = t["pair"].reshape(len(r), 2, 2)
    matches = np.sort(member.min(2) * 5 + member.max(2) - 5, axis=1)
    actual = y["separate"]
    truth = (matches[:, 0, None] == A) & (matches[:, 1, None] == B) & actual[:, None]
    v = sides(z["valid"])[0]
    allowed = v[:, A] & v[:, B]
    feasible = allowed.any(1)
    np.testing.assert_array_equal(truth.sum(1), actual)
    assert not (truth & ~allowed).any()
    with np.load(OUT / "cascadepath-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        event = f["live"][:, list(f["targets"]).index("separate")] * feasible
    desc = pool(z)
    base = np.concatenate([desc[k] for k in ["base", "velocity"]], axis=2)
    x = dict(motion=base, full=np.concatenate([base, desc["side"]], axis=2))
    values = {k: np.zeros((len(r), 25)) for k in x}
    for step, (a, b) in enumerate(partners(d, r, n, "both", True)):
        train = a & actual
        for name, mat in x.items():
            beta = fit(mat[train], allowed[train], truth[train])
            values[name][b] = mat[b] @ beta
        if step % 25 == 0:
            print(step, flush=True)
    with np.load(OUT / "edgejoint-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        values["first"] = np.log(sum(sides(f["full"][:, :50])).clip(min=1e-20))
    values["live"] = np.log(sum(sides(score(z, True))).clip(min=1e-20))
    prob = {}
    for key, q in values.items():
        raw = q[:, A] + q[:, B]
        raw[~allowed] = -np.inf
        raw[~feasible] = 0
        p = softmax(raw, axis=1)
        p[~feasible] = 0
        assert not p[~allowed].any()
        np.testing.assert_allclose(p.sum(1), feasible, atol=1e-6)
        prob[key] = p
    np.savez(OUT / "cascadepick-local.npz", r=r, event=event, **{k: v.astype("f") for k, v in prob.items()})
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    ids = first(event >= 0.20, rd, sec)
    call = np.zeros(len(r), bool)
    call[ids] = True
    rows = []
    for scope, m in dict(given=actual, core=actual & (r < n), extra=actual & (r >= n), all=r >= 0, alert=call).items():
        frame = d.iloc[r[m]]
        w = np.ones(len(frame)) / len(frame)
        stats = {}
        for key, p in prob.items():
            q = p[m]
            top = q.argmax(1)
            v = M[top]
            hit = ((truth[m].astype("f") @ M) * v).sum(1)
            if scope in ("all", "alert"):
                q = q * event[m, None]
            stats[key] = (((q - truth[m]) ** 2).sum(1), hit, q.max(1))
        u, b, p = stats["full"]
        for ref in ("motion", "live", "first"):
            old, c, _ = stats[ref]
            rows.append(
                dict(
                    scope=scope,
                    ref=ref,
                    n=m.sum(),
                    events=actual[m].sum(),
                    one=(b >= 1).sum(),
                    both=(b == 2).sum(),
                    ref_one=(c >= 1).sum(),
                    ref_both=(c == 2).sum(),
                    early=((b == 2) & (t["lead"][m] >= 64)).sum(),
                    forecast=w @ p,
                    base=w @ old,
                    brier=w @ u,
                    gain=w @ (old - u),
                    **compare(frame, old - u, w),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cascadepick.csv", index=False)
    print(df.iloc[:, :13].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
