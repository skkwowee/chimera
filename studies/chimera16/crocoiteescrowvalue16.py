"""Round value of imminent casualty forecasts. Compare direct state,
residual odds and a mixture over player survival. The mixture assumes
conditionally independent deaths, an approximation tested on held series."""

import numpy as np
import pandas as pd
from crocoiteescrowcue16 import FILE as CUES
from crocoiteescrowten16 import FILE, NAMES, OUT, development, g, sample
from crocoiteonairprice16 import design, m, score, units


def distribution(p):
    # PMF of CT deaths plus T nondeaths, minus five for the signed margin.
    v = np.ones((len(p), 1))
    for j in range(10):
        q = p[:, j, None] if j >= 5 else 1 - p[:, j, None]
        zero = np.zeros_like(q)
        v = np.c_[v * (1 - q), zero] + np.c_[zero, v * q]
    np.testing.assert_allclose(v.sum(1), 1.0, atol=1e-6)
    return v


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(CUES) as c:
        for key in ("s", "h", "u", "q", "v", "y"):
            np.testing.assert_array_equal(f[key], c[key])
        s, h, u, q, v, target = [f[k] for k in ("s", "h", "u", "q", "v", "y")]
        a = z["x"][s, np.searchsorted(z["off"], h)]
        live = a[:, :, 5] > 0
        np.testing.assert_array_equal(np.where(live), (q, v))
        rays = z["view"][s, np.searchsorted(z["hs"], h), :, :, None]
        x = design(d, z, s, h, a, live, rays)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        y = d.win.to_numpy()[z["r"][s]].astype(float)
        plan = units(
            dict(r=ids),
            r,
            dict(
                all=h >= 0,
                onset=h == 0,
                late=h == 32,
                intact=live.all(1),
                even=live[:, :5].sum(1) == live[:, 5:].sum(1),
            ),
        )
        i = z["i"][s]
        role = (v == i[q]) | (v == u[q])
        player = units(dict(r=ids), r[q], dict(all=q >= 0, duel=role, others=~role))
        sign = np.where(np.arange(10) < 5, -1.0, 1.0)

        def pack(p):
            out = np.zeros(live.shape)
            out[q, v] = p[:, 0]
            return out

        truth = pack(target)
        margin = truth @ sign
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            bank.update(
                {key.removeprefix(split + "_"): c[key].astype(float) for key in c.files if key.startswith(split + "_")}
            )
            losses = {name: (p - target) ** 2 for name, p in bank.items() if name != "direct"}
            score(rows, d, player, split, "actors", losses, NAMES, "full")
            score(
                rows,
                d,
                player,
                split,
                "death",
                {k: ((p[:, 0] - target[:, 0]) ** 2)[:, None] for k, p in bank.items()},
                ["dead"],
                "full",
            )
            probs = {name: pack(p) for name, p in bank.items()}
            duel = (np.arange(10) == u[:, None]) | (np.arange(10) == i[:, None])
            probs.update(
                fight=np.where(duel, probs["full"], probs["basic"]),
                outside=np.where(duel, probs["basic"], probs["full"]),
            )
            score(
                rows,
                d,
                plan,
                split,
                "margin",
                {k: ((p @ sign - margin) ** 2)[:, None] for k, p in probs.items()},
                ["margin"],
                "full",
            )
            base, anchor, slope, expected = np.zeros((4, len(s)))
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                xx, st = m.transform(x, train)
                xt = st(x[test])
                base[test] = xt @ m.logistic(xx, y[train], penalty=120)
                beta = m.logistic(np.c_[xx, 4 * margin[train]], y[train], penalty=120)
                anchor[test] = xt @ beta[:-1]
                slope[test] = beta[-1] * 4
                expected[test] = xt @ np.linalg.solve(xx.T @ xx + np.eye(xx.shape[1]), xx.T @ margin[train])
            board = m.expit(anchor[:, None] + slope[:, None] * np.arange(-5, 6))
            pred = dict(state=m.expit(base))
            for name, p in probs.items():
                pmf = distribution(p)
                np.testing.assert_allclose(pmf @ np.arange(-5, 6), p @ sign, atol=1e-6)
                pred["mix_" + name] = (pmf * board).sum(1)
                pred["delta_" + name] = m.expit(base + slope * (p @ sign - expected))
                pred["half_" + name] = (pred["mix_" + name] + pred["state"]) / 2
            err = {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}
            for ref in ("mix_full", "half_full"):
                score(rows, d, plan, split, ref, err, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteescrowvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
