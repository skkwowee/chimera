"""From a possible exchange to C4 access at five seconds.

Fit three binary logits in each training fold. First forecast any near
carrier or recorded plant, then plant within that group and open access
among remaining near carriers. At prediction, integrate over all 56
sets of up to two gun casualties. Training conditions on the observed set
without assuming losses precede C4 movement. Controls keep the same
model with only aggregate losses, swapped victim locations or no losses.
Only the diagnostic selects the true held set.
"""

import numpy as np
import pandas as pd
from breachfield16 import fields
from breachgrid16 import grid
from commitjoint16 import fitlog
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from volleyfirst16 import folds


def fit(x, y, a, b, code, change=None):
    width = x.shape[1]
    u = np.flatnonzero(a)
    train = x[u] if change is None else np.c_[x[u], change[u, code[u]]]
    labels = y[u]
    cond = [u >= 0, labels > 0, (labels == 1) | (labels == 2)]
    obj = [labels > 0, labels == 3, labels == 2]
    p = []
    for mask, truth in zip(cond, obj, strict=True):
        model = fitlog(train[mask], truth[mask], 0.16)
        beta = model.coef_[0]
        log = x[b] @ beta[:width] + model.intercept_[0]
        score = log[:, None] if change is None else log[:, None] + change[b] @ beta[width:]
        p.append(expit(score))
    start, plant, clear = p
    near = start * (1 - plant)
    return np.stack([1 - start, near * (1 - clear), near * clear, start * plant], axis=2)


def assessment(d, r, y, bank, split, pairs, scope="all"):
    rows = []
    wt = np.ones(len(r)) / len(r)
    truth = np.eye(4)[y]
    metrics = dict(
        state=np.eye(4),
        arrive=np.array([[0, 1, 1, 1]]).T,
        open=np.array([[0, 0, 1, 0]]).T,
        access=np.array([[0, 0, 1, 1]]).T,
        plant=np.array([[0, 0, 0, 1]]).T,
    )
    for task, matrix in metrics.items():
        if scope != "all" and task not in ("state", "access"):
            continue
        error = {k: (((p - truth) @ matrix) ** 2).sum(1) for k, p in bank.items()}
        for name, ref in pairs:
            gain = error[ref] - error[name]
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task=task,
                    model=name,
                    ref=ref,
                    n=len(y),
                    base=wt @ error[ref],
                    brier=wt @ error[name],
                    gain=wt @ gain,
                    observed=(truth @ matrix)[:, 0].mean(),
                    predicted=(bank[name] @ matrix)[:, 0].mean(),
                    **compare(d.iloc[r], gain, wt),
                )
            )
    return rows


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    f = fields()
    g = grid()
    r = g["r"]
    np.testing.assert_array_equal(f["r"], r)
    y = g["state"]
    code = g["code"]
    fixed = np.c_[f["state"], f["route"], f["velocity"], f["face"], f["lane"]]
    forms = dict(
        direct=None,
        count=f["count"],
        full=np.concatenate([f["count"], f["names"]], axis=2),
        wrong=np.concatenate([f["count"], f["swapped"]], axis=2),
    )
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        with np.load(OUT / f"breachgrid-{split}-local.npz") as z:
            np.testing.assert_array_equal(r[use], z["r"])
            base = z["pressure"]
            attack = z["attack"]
        bank = {k: np.zeros((use.sum(), 4)) for k in [*forms, "attack", "diagnostic", "none"]}
        table = np.zeros((use.sum(), 56, 4), dtype="f")
        for it, (a, b) in enumerate(groups):
            test = b[use]
            assert not (a & b).any()
            for name, change in forms.items():
                p = fit(fixed, y, a, b, code, change)
                if change is None:
                    bank[name][test] = p[:, 0]
                    continue
                bank[name][test] = (p * base[test, :, None]).sum(1)
                if name == "full":
                    table[test] = p
                    bank["attack"][test] = (p * attack[test, :, None]).sum(1)
                    bank["diagnostic"][test] = p[np.arange(len(p)), code[b]]
                    bank["none"][test] = p[:, 0]
            if it % 15 == 0:
                print(split, it, flush=True)
        for q in bank.values():
            np.testing.assert_allclose(q.sum(1), 1)
        np.savez(
            OUT / f"breachflow-{split}-local.npz",
            r=r[use],
            table=table,
            **{k: v for k, v in bank.items() if k != "diagnostic"},
        )
        pairs = [("full", k) for k in ("direct", "count", "wrong", "attack", "none")] + [
            ("diagnostic", "full"),
            ("count", "direct"),
        ]
        scopes = {"all": use}
        if split == "strict":
            scopes.update(
                away=~g["already"],
                near=g["already"],
                core=r < n,
                extra=r >= n,
                observed=~g["unknown"],
                held=f["state"][:, 9] > 0,
            )
        for scope, mask in scopes.items():
            rows.extend(
                assessment(
                    d,
                    r[mask],
                    y[mask],
                    {key: q[mask[use]] for key, q in bank.items()},
                    split,
                    pairs if scope == "all" else pairs[:3],
                    scope,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "breachflow.csv", index=False)
    print(df.query("split=='strict' and scope=='all' and task=='state'").iloc[:, :9].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
