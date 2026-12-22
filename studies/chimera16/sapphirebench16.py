"""Sapphire. Separate actual loss of the advantage from the response.

Price each forecast on every held clock after the eligible gun kill.
Also compare conditional response Brier on the realized drops as a
diagnostic. No realized outcome enters any predictor. Fit three
separate training-fold logistic regressions for loss, change given
loss, recovery given change. Use Orchid's current geometry and
resource controls. Recombine different loss and recovery models at
the same clock. Development only, exploratory after scoring Relay.
"""

import numpy as np
import pandas as pd
from orchidvalue16 import design, fit, intercept, predictors
from orchidvalue16 import read as dataset
from sapphirescore16 import OUT, SPLITS, bootstrap, development, load, panels, read, targets, truth, unpack, values
from scipy.special import expit


def separate(z, t, ctrl, s, i):
    f = truth(z, t, np.arange(len(z["i"])))
    drop = f["drop"]
    change = f["back"] | f["through"]
    h = t["ahead"]
    out = np.zeros((len(i), 3))
    for tr, te in zip(z["train"][s], z["test"][s], strict=True):
        held = te[i]
        if not held.any():
            continue
        train = tr & h
        assert not (train & te).any()

        def model(use, y, test=i[held]):
            x = intercept(design(ctrl, use))
            b = fit(x[use], y[use].astype(float), 160)
            return expit(x[test] @ b)

        p = model(train, drop)
        move = model(train & drop, change)
        win = model(train & change, f["back"])
        out[held] = p[:, None] * np.c_[1 - move, move * win, move * (1 - win)]
    return out


def main():
    z, _ = load()
    t = targets(z)
    a = dataset()
    np.testing.assert_array_equal(a["kills"], z["kills"])
    ctrl = predictors(a)[1]
    d = development()[0]
    rows = []
    for s in SPLITS:
        bank = {}
        for key in ("relay", "direct", "joint") + (
            ("lane", "wrong", "quiet", "peer", "still", "swap") if s == "strict" else ()
        ):
            i, q, _ = read(z, s, key)
            g = panels(z, t, i)["ahead"]
            j = i[g]
            price = values(z, j, unpack(q[g]))
            bank[key] = np.column_stack([price[k] for k in ("wait", "back", "through")])
        bank["logistic"] = separate(z, t, ctrl, s, j)
        bank["mean"] = (bank["relay"] + bank["direct"] + bank["joint"]) / 3
        bank["blend"] = (bank["mean"] + bank["logistic"]) / 2
        y = truth(z, t, j)
        target = np.column_stack([y[k] for k in ("wait", "back", "through")])
        drop = y["drop"]
        np.testing.assert_array_equal(drop, target.sum(1))
        other = target[:, 1:].any(1)
        keep = {
            "path": np.ones(len(j), bool),
            "drop": np.ones(len(j), bool),
            "fixed": np.ones(len(j), bool),
            "post": drop,
            "continuation": drop,
            "which": other,
        }
        stats = {label: bootstrap(d, z["r"][j[mask]]) for label, mask in keep.items()}

        def losses(p, truth=target, yes=drop, ref=bank["relay"], use=keep):
            assert np.isfinite(p).all() and p.min() >= 0 and p.sum(1).max() < 1.00001
            conditional = p / p.sum(1, keepdims=True)

            def score(v):
                return ((v - truth) ** 2).sum(1) + (v.sum(1) - yes) ** 2

            match = ref.sum(1, keepdims=True) * conditional
            out = dict(
                path=score(p),
                drop=(p.sum(1) - yes) ** 2,
                fixed=score(match),
                post=((conditional - truth) ** 2).sum(1),
                continuation=(conditional[:, 0] - truth[:, 0]) ** 2,
                which=(p[:, 1] / p[:, 1:].sum(1) - truth[:, 1]) ** 2,
            )
            return {k: v[use[k]] for k, v in out.items()}

        results = {k: losses(p) for k, p in bank.items()}
        pairs = [("relay", key) for key in bank if key != "relay"] + [("blend", "mean"), ("blend", "logistic")]
        for model, ref in pairs:
            for task, v in results[model].items():
                q = results[ref][task]
                rows.append(
                    dict(
                        split=s,
                        task=task,
                        ref=ref,
                        model=model,
                        n=len(v),
                        base=q.mean(),
                        score=v.mean(),
                        **stats[task](q - v),
                    )
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "sapphirebench.csv", index=False, float_format="%.10f")
    print(frame.query("split=='strict' and ref=='lane'").to_string(index=False))


if __name__ == "__main__":
    main()
