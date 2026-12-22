"""Orchid. Compare player contact paths with all team outgoing conversions.

Fit the same residual round-value adjustment as orchidvalue16 using each
team's expected number of players killed by their first exchange opponent.
Test a simple average with the outgoing model, then expand to separate
endings and exposure before firing. A sum of expectations requires no
assumption of independence between players. Incoming and outgoing refer
to different events when engagements overlap. All scores exploratory.
"""

import numpy as np
import pandas as pd
from orchidnet16 import OUT, SPLITS, load, path, targets
from orchidvalue16 import design, evaluate, first, fit, intercept, observed, panel, predictors, read, relative
from scipy.special import expit


def features(f, hero):
    p = f.reshape(-1, 10, 5, 2, 3, 6).sum((2, 3))

    def by_side(x):
        return relative(x, hero)

    outcome = p.sum(2)
    incoming = by_side(outcome[:, :, 2])
    killed = by_side(outcome[:, :, 2] + outcome[:, :, 1] + outcome[:, :, 3])
    credits = by_side(outcome[:, :, 0] + outcome[:, :, 1])

    def stack(q):
        return np.column_stack([by_side(v) for v in np.moveaxis(q.reshape(len(q), 10, -1), 2, 0)])

    return dict(
        incoming=incoming,
        killed=killed,
        credits=credits,
        both=np.c_[incoming, credits],
        fate=stack(outcome),
        full=stack(p),
    )


def model(z, t, s, ix, base, control):
    with np.load(path(s, "flow")) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"][ix])
        pred = f["pred"][:, :-1].reshape(-1, 10, 181)[:, :, :180].astype(float)
    expected = features(pred, z["i"][ix])
    truth = np.zeros((len(z["i"]), 10, 181))
    np.put_along_axis(truth, t["code"][:, :, None], 1, axis=2)
    events = features(truth[:, :, :180], z["i"])
    with np.load(OUT / "islegrid-local.npz") as f:
        test = f[s + "_test"][:, np.searchsorted(f["r"], z["r"][ix])]
    assert np.all(test.sum(0) == 1)
    won = np.where(z["sign"] > 0, z["frame"].win, 1.0 - z["frame"].win)
    bank = {k: np.zeros(len(ix)) for k in events}
    for tr, te in zip(z["train"][s], test, strict=True):
        if not te.any():
            continue
        u = tr & z["active"]
        v = ix[te]
        assert not np.intersect1d(z["r"][u], z["r"][v]).size
        features_at = intercept(design(control, u))
        a, b = features_at[u], features_at[v]
        beta = fit(a, won[u], 180)
        p, q = expit(a @ beta), expit(b @ beta)
        w = p * (1 - p)
        prior = np.eye(a.shape[1]) * 180
        prior[0, 0] = 0
        lhs = a.T @ (w[:, None] * a) + prior
        for key, hist in events.items():
            scale = hist[u].std(0).clip(0.08)
            raw = hist[u] / scale
            shift = np.linalg.solve(lhs, a.T @ (w[:, None] * raw))
            e = raw - a @ shift
            effect = np.linalg.solve(e.T @ (w[:, None] * e) + 100 * np.eye(e.shape[1]), e.T @ (won[u] - p))
            x = expected[key][te] / scale
            bank[key][te] = np.clip(
                base[te] + 0.5 * z["sign"][v] * q * (1 - q) * ((x - b @ shift) @ effect), 0.001, 0.999
            )
    return bank


def main():
    z = read()
    raw, control = predictors(z)
    q, loss, shot = observed(z)
    separate, _ = load()
    np.testing.assert_array_equal(separate["kills"], z["kills"])
    t = targets(separate)
    del separate
    rows = []
    for s in SPLITS:
        ix, b, _ = panel(z, q, loss, shot, raw, control, s)
        bank = model(z, t, s, ix, b["challenge"], control)
        tests = [("chain", k) for k in bank]
        bank.update(chain=b["chain"], challenge=b["challenge"], blend=0.5 * (b["chain"] + bank["incoming"]))
        tests += [("chain", "blend"), ("challenge", "blend"), ("challenge", "incoming")]
        for key, g in dict(all=np.arange(len(ix)), first=first(z["r"][ix], z["tick"][ix], -ix)).items():
            frame = z["frame"].iloc[ix[g]].reset_index(drop=True)
            evaluate(
                rows,
                s,
                "kill",
                key,
                frame,
                frame.win.to_numpy(float),
                {k: v[g] for k, v in bank.items()},
                tests,
                np.ones(len(g)),
                task="win",
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "orchidpressure.csv", index=False, float_format="%.10f")
    print(table.query("scope=='all' and model=='blend' and ref=='chain'").to_string(index=False))


if __name__ == "__main__":
    main()
