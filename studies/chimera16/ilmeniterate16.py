"""Ilmenite. Calibrate fresh reply odds from nested training series.

Keep the conditional name and outcome law given fresh or not fresh.
Refit controls with name-first training. Exploratory +16 follow-up.
"""

import numpy as np
import pandas as pd
from hematitebank16 import load as small
from ilmeniteowner16 import INNER, MAIN, OUT, SPLITS, TEST, path
from ilmenitescore16 import bootstrap, development, load, loss, past, read, tasks, truth
from scipy.special import expit, logit


def adjust(z, raw, s, p):
    ix = np.where(raw["age"] == 16)[0]
    tr, te = z["train_" + s], z["test_" + s]
    inner = np.zeros((*tr.shape, 5))
    used = np.zeros_like(tr, int)
    for k in INNER:
        with np.load(path(s, k)) as f:
            a, b = f["row"], f["index"]
            j = np.searchsorted(ix, b)
            np.testing.assert_array_equal(ix[j], b)
            inner[a, j] = f["fresh"]
            np.add.at(used, (a, j), 1)
    np.testing.assert_array_equal(used, tr)
    quiet = (z["live"] & (z["flags"][:, :, 1] == 0)).sum(1)
    y = z["fresh"].astype(float)
    mass = tasks(z, p)["fresh"]

    def design(r, i):
        total = r.sum(1)
        off = logit(np.clip(total, 1.0e-6, 1 - 1.0e-6))
        return np.c_[np.ones(len(off)), off + 2.5, r.max(1) / total.clip(1e-8) - 0.7, quiet[i] - 2], off

    new = np.zeros(len(y))
    for i, (a, b) in enumerate(zip(tr, te, strict=True)):
        a = a & (quiet > 0)
        x, o = design(inner[i, a], a)
        w = np.zeros(4)
        reg = np.diag([16.0, 30.0, 25.0, 80.0])
        for _ in range(8):
            pred = expit(o + x @ w)
            grad = x.T @ (y[a] - pred) - reg @ w
            w += np.linalg.solve(x.T @ ((pred * (1 - pred))[:, None] * x) + reg, grad)
        x, o = design(mass[b], b)
        new[b] = expit(o + x @ w) * (quiet[b] > 0)
    m = mass.sum(1)
    preserve = np.arange(91) % 18 >= 6
    q = p.copy()
    q[:, np.flatnonzero(preserve)] *= (new / m.clip(1e-10))[:, None]
    q[:, np.flatnonzero(~preserve)] *= ((1 - new) / (1 - m).clip(1e-10))[:, None]
    np.testing.assert_allclose(q[:, :91].sum(1), 1, atol=3e-6)
    return q


def main():
    raw = load()
    z = small()
    ix = raw["age"] == 16
    y = truth(z)
    rows = []
    stat = bootstrap(development()[0], z["r"])
    for s in SPLITS:
        for field in ("r", "tick", "v", "age", "code"):
            np.testing.assert_array_equal(raw[field][ix], z[field])
        for prefix in ("train_", "test_"):
            np.testing.assert_array_equal(raw[prefix + s][:, ix], z[prefix + s])
        bank = {k: read(raw, s, k)[ix] for k in ("owner", "split", "direct")}
        for k in ("cover", "deaf"):
            bank["old_" + k] = past(raw, s, k, ix)[ix]
        bank["adjust"] = adjust(z, raw, s, bank["owner"])
        for k in MAIN + (TEST if s == "strict" else ()):
            with np.load(path(s, k)) as f:
                for field in ("r", "tick", "v"):
                    np.testing.assert_array_equal(z[field], f[field])
                bank[k] = np.c_[f["pred"], np.zeros((len(z["r"]), 40))]
        main = tasks(z, bank["owner"])
        for k, p in bank.items():
            if k == "owner":
                continue
            a = tasks(z, p)
            for task in (
                "fresh",
                "fresh_any",
                "reply",
                "secure",
                "second",
                "convert",
                "avenge",
                "trade",
                "safe",
                "joint",
            ):
                l1 = loss(y[task], a[task])
                l2 = loss(y[task], main[task])
                rows.append(
                    dict(split=s, ref=k, metric=task, n=len(l1), base=l1.mean(), score=l2.mean(), **stat(l1 - l2))
                )
        np.savez(
            OUT / f"ilmeniterate-{s}-local.npz",
            r=z["r"],
            tick=z["tick"],
            v=z["v"],
            **{k: bank[k] for k in ("owner", "deaf", "adjust", "direct", "split")},
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "ilmeniterate.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and metric=='fresh'").to_string(index=False))


if __name__ == "__main__":
    main()
