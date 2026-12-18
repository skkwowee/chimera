"""Score first-shot identity and first damage, retaining same-side probability controls."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from openrace16 import targets
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression


def shooter(z):
    return np.c_[z[:, :10] + z[:, 10:20], z[:, -1]]


def success(z):
    return np.c_[z[:, 10:20], 1 - z[:, 10:20].sum(1)]


def side(z):
    return np.c_[z[:, :20].reshape(-1, 4, 5).sum(2), z[:, -1]]


def preserve(p, q):
    source = p[:, :20].reshape(-1, 4, 5)
    other = q[:, :20].reshape(-1, 4, 5)
    z = other * (source.sum(2, keepdims=True) / other.sum(2, keepdims=True).clip(min=1e-30))
    out = np.c_[z.reshape(-1, 20), p[:, -1]]
    np.testing.assert_allclose(side(out), side(p), atol=1e-6)
    return out


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y, landed, gun, hit = targets()
    actual = side(y)
    state = context(d, h)[1]
    recent = np.load(OUT / "fireclock-local.npz")["counts"][:n, -1].any(1)
    rows = []
    for split in ("maps", "teams"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        raw = dict(np.load(OUT / f"openrace-{split}-local.npz"))
        value = np.full((n, 5), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            reg = LogisticRegression(C=0.25, max_iter=400).fit(np.c_[state[tr], actual[tr]], d.win.to_numpy()[tr])
            for k in range(5):
                value[te, k] = reg.predict_proba(np.c_[state[te], np.tile(np.eye(5)[k], (len(te), 1))])[:, 1]
        for key in ("base", "motion", "swap", "prior"):
            p, q = raw[key], raw["joint"]
            fixed = preserve(p, q)
            adj = (ref + 0.5 * ((side(q) - side(p)) * value).sum(1)).clip(0, 1)
            for group, m in dict(all=np.ones(n, bool), quiet=~recent, ongoing=recent).items():
                f = dev.iloc[np.flatnonzero(m)]
                w = weights(f)
                for task, t, a, b in [
                    ("first", shooter(y[:n]), shooter(p), shooter(q)),
                    ("joint", y[:n], p, q),
                    ("fixed", y[:n], p, fixed),
                    ("success", success(y[:n]), success(p), success(q)),
                    ("side", actual[:n], side(p), side(q)),
                    ("win", dev.win.to_numpy(), ref, adj),
                ]:
                    loss = (a[m] - t[m]) ** 2
                    new = (b[m] - t[m]) ** 2
                    if t.ndim == 2:
                        loss, new = loss.sum(1), new.sum(1)
                    rows.append(
                        dict(
                            split=split,
                            group=group,
                            control=key,
                            task=task,
                            n=len(f),
                            baseline=w @ loss,
                            brier=w @ new,
                            ece=score(b[m], t[m], w)["ece"] if t.ndim == 1 else np.nan,
                            **interval(f, w, loss - new),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "openscore.csv", index=False)
    rows = []
    for group, m in dict(all=np.ones(n, bool), quiet=~recent, ongoing=recent).items():
        for t in (8, 16, 32):
            g = gun[:n][m]
            a = hit[:n][m]
            first = g.min(1)
            damage = a.min(1)
            valid = (first <= t) & ((g == first[:, None]).sum(1) == 1)
            unique = (damage <= t) & ((a == damage[:, None]).sum(1) == 1)
            both = valid & unique & (damage >= first)
            same = both & (g.argmin(1) == a.argmin(1))
            rows.append(
                dict(
                    group=group,
                    ticks=t,
                    n=len(g),
                    gun=valid.sum(),
                    tie=((first <= t) & ~valid).sum(),
                    damage=unique.sum(),
                    both=both.sum(),
                    same=same.sum(),
                    instant=(same & (first == damage)).sum(),
                    ally=(both & ~same & (g.argmin(1) // 5 == a.argmin(1) // 5)).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "openlabels.csv", index=False)


if __name__ == "__main__":
    main()
