"""Anorthite. Price predicted directed exchanges in training games.

Use future counts and actual exchanges to learn a logistic price
within each training fold. At evaluation integrate over the 36
predicted count outcomes, inserting the same predicted team totals
in each branch. This plug-in assumes mean exchange effects do not
depend on the branch. It may double count losses. Compare identical
count forecasts without exchange terms and replace only the pair
forecasts at inference. A direct logistic model on the same present
material plus pair geometry is also refitted. Spectator only.
"""

import numpy as np
import pandas as pd
from anorthitenet16 import SPLITS, path
from axinitenet16 import path as old
from axiniteprice16 import OUT, bootstrap, common, data, development, interactions, prices, read
from citrinevalue16 import logistic, scale
from scipy.special import expit
from tourmaliniteprice16 import joint, team


def totals(z, t):
    hit0, hit, kill, safe, trade, kept = t.astype(float).transpose(3, 0, 1, 2)
    now = z["32_ten_x"][:, -1]
    armed = (now[:, :, 7] >= 3200).reshape(-1, 2, 5)[:, ::-1, None, :]
    danger = z["access"][:, 2, :, 0, 0].reshape(-1, 2, 5)[:, ::-1, None, :]

    def victim(x):
        return np.broadcast_to(x, (len(t), 2, 5, 5)).reshape(-1, 10, 5)

    cols = np.stack([hit0, hit - kill, kill, safe, trade, kept, kill * victim(armed), kill * victim(danger)], 3)
    return np.concatenate([(cols * m[:, :, None, None]).sum((1, 2)) for m in team(z)], 1)


def current(z):
    # Per side, include the largest and cumulative live pair signals.
    e = z["edge"][..., [0, 1, 5, 13, 14, 16, 23, 24]]
    out = []
    for m in team(z):
        f = e * (z["valid"] & m[:, :, None])[..., None]
        out.extend([f.sum((1, 2)), f.max((1, 2))])
    return np.c_[common(z), np.concatenate(out, 1)]


def calculate(z, s, x, q, forecasts):
    u, v = np.indices((6, 6)).reshape(2, -1)
    table = np.c_[
        u, v, u - v, (u - v) / (u + v + 1), np.log((u + 0.4) / (v + 0.4)), u == 0, v == 0, u == 1, v == 1
    ].astype("f")
    alive = ~z["ten_y"][:, :, 2].astype(bool)
    a, b = team(z)
    state = 6 * (alive & a).sum(1) + (alive & b).sum(1)
    y = z["win"].astype("f")
    truth = totals(z, z["edge_y"])
    pred = {k: np.zeros(len(y)) for k in forecasts}
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        base = scale(x, tr)(x)
        d = base.shape[1]
        w = logistic(np.c_[base[tr], 2 * table[state[tr]], truth[tr]].astype("f"), y[tr])
        odds = (base[te] @ w[:d])[:, None] + 2 * (table @ w[d : d + 9])[None]
        for k, f in forecasts.items():
            shift = f[te] @ w[d + 9 :]
            pred[k][te] = (q[te] * expit(odds + shift[:, None])).sum(1)
    return pred


def main():
    z = data()
    d = development()[0]
    y = z["win"].astype(float)
    idx = np.lexsort((np.arange(len(y)), z["tick"], z["r"]))
    head = idx[np.r_[True, np.diff(z["r"][idx]) != 0]]
    groups = dict(all=np.arange(len(y)), first=head)
    stats = {k: bootstrap(d, z["r"][m]) for k, m in groups.items()}
    rows = []
    for s in SPLITS:
        p = read(z, path(s, "mirror"))
        q = joint(z, p)[0]
        forecasts = {"mirror": totals(z, interactions(z, p))}
        for k in ("companion", "rival", "lagged", "flat", "directed"):
            file = old if k in ("flat", "directed") else path
            forecasts[k] = totals(z, interactions(z, read(z, file(s, k))))
        for k, cols in [("no_timing", [0]), ("no_safe", [3, 4, 5]), ("no_target", [6, 7])]:
            f = forecasts["mirror"].copy()
            # Inference-only sensitivity. Remove both teams' indicated totals.
            f[:, np.r_[cols, np.array(cols) + 8]] = 0
            forecasts[k] = f
        for design, x in [("material", common(z)), ("geometry", current(z))]:
            direct, rate = prices(z, s, x)
            values = calculate(z, s, x, q, forecasts)
            values.update(direct=direct, counts=rate(q))
            for scope, ix in groups.items():
                a = values["mirror"][ix]
                err = (a - y[ix]) ** 2
                for k, b in values.items():
                    if k == "mirror":
                        continue
                    ref = (b[ix] - y[ix]) ** 2
                    rows.append(
                        dict(
                            split=s,
                            design=design,
                            scope=scope,
                            ref=k,
                            n=len(ix),
                            mean=a.mean(),
                            observed=y[ix].mean(),
                            base=ref.mean(),
                            score=err.mean(),
                            **stats[scope](ref - err),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anorthiteconvert.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and ref=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
