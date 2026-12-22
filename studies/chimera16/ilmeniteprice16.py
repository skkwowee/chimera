"""Ilmenite. From spectator slot forecasts to count and win distributions.

Primary slot death Brier averaged over live players, then injuries.
Integrate the independent slot probabilities over exact remaining
counts. Actual counts enter the fitted win law only on training rows.
Compare a logistic direct model with the same ledger, spectator
material and pooled actor inputs. Neither these probabilities nor
observed opposing equipment belong in player prompts. Use series
uncertainty at fixed forecasts. No effect estimates.
"""

import numpy as np
import pandas as pd
from citrinevalue16 import logistic, scale
from history16 import development
from ilmeniteten16 import MAIN, OUT, SPLITS, TEST, features, load, path
from rotateroute16 import bootstrap
from scipy.special import expit


def counts(live, p, side):
    a = np.zeros((len(p), 2, 6))
    a[:, :, 0] = 1
    for j in range(5):
        stay = ((1 - p[:, j::5]) * live[:, j::5])[:, :, None]
        a = a * (1 - stay) + np.roll(a, 1, axis=2) * stay
    np.testing.assert_allclose(a.sum(2), 1, atol=2.0e-6)
    rev = a[np.arange(len(a))[:, None], side[:, None] ^ np.arange(2)]
    return (rev[:, 0, :, None] * rev[:, 1, None, :]).reshape(-1, 36)


def price(z, s, y, ally):
    live = z["ten_live"]
    x = z["ten_x"][:, -1]
    hp, armor, gear = x[:, :, 5:8].transpose(2, 0, 1)
    mat = np.stack([hp, armor, gear, gear >= 3200, hp <= 40, x[:, :, 8] > 0], 2)

    def pool(v, which):
        return (v * (live & which)[:, :, None]).sum(1)

    ledger = np.c_[z["cost"], pool(mat, ally), pool(mat, ~ally)]
    role = features(z, "graph")[0]
    u = np.c_[ledger, pool(role, ally), pool(role, ~ally)]
    a, b = np.indices((6, 6)).reshape(2, -1)
    table = np.c_[
        a, b, a - b, (a - b) / (a + b + 1), np.log((a + 0.4) / (b + 0.4)), a == 0, b == 0, a == 1, b == 1
    ].astype("f")
    truth = counts(live, y[:, :, 2], z["side"])
    idx = truth.argmax(1)
    assert np.all(truth.max(1) == 1)
    roll = np.empty((len(ally), 36))
    direct = np.zeros(len(ally))
    stock = direct.copy()
    win = z["win"].astype("f")
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        h = scale(ledger, tr)(ledger)
        norm = scale(u, tr)(u)
        w = logistic(np.c_[h[tr], table[idx[tr]] * 2], win[tr])
        roll[te] = expit((h[te] @ w[: h.shape[1]])[:, None] + 2 * (table @ w[h.shape[1] :])[None])
        stock[te] = expit(h[te] @ logistic(h[tr], win[tr]))
        direct[te] = expit(norm[te] @ logistic(norm[tr], win[tr]))
    return truth, roll, dict(stock=stock, pooled=direct)


def main():
    z = load()
    y = z["ten_y"].astype(float)
    live = z["ten_live"]
    ally = np.arange(10)[None, :] // 5 == z["side"][:, None]
    d = development()[0]
    stat = bootstrap(d, z["r"])
    principal = (np.arange(10) == z["v"][:, None]) | (np.arange(10) == z["ten_k"][:, None])
    rows = []
    for s in SPLITS:
        truth, roll, bank = price(z, s, y, ally)
        losses = {}
        for k in MAIN + (TEST if s == "strict" else ()):
            with np.load(path(s, k)) as f:
                for col in ("r", "tick", "v"):
                    np.testing.assert_array_equal(z[col], f[col])
                p = f["pred"].astype(float)
            if k != "action":
                bank["head_" + k] = p[:, -1]
            if k == "direct":
                continue
            q = p[:, :120].reshape(-1, 10, 12)
            v = counts(live, q[:, :, 2], z["side"])
            bank[k] = (roll * v).sum(1)
            scores = dict(counts=((truth - v) ** 2).sum(1))
            for name, j in dict(
                death=2, early=0, fire=3, hit=6, kill=7, secure=8, trade=9, safe=10, pair=2, rest=2
            ).items():
                if k == "death" and j != 2:
                    continue
                mask = live & (principal if name == "pair" else ~principal if name == "rest" else True)
                scores[name] = (((y[:, :, j] - q[:, :, j]) ** 2) * mask).sum(1) / mask.sum(1)
            losses[k] = scores
        for k, p in bank.items():
            losses.setdefault(k, {})["win"] = (p - z["win"]) ** 2
        for k, a in losses.items():
            if k == "graph":
                continue
            for name, v in a.items():
                b = losses["graph"][name]
                rows.append(
                    dict(
                        split=s,
                        scope="spectator",
                        ref=k,
                        metric=name,
                        n=len(v),
                        base=v.mean(),
                        score=b.mean(),
                        **stat(v - b),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "ilmeniteprice.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and metric=='death'").to_string(index=False))


if __name__ == "__main__":
    main()
