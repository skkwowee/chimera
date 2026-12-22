"""Anorthite. Does naming the likely shooter help forecast later losses?

Primary strict count distribution versus the mirror network.
The assignment task has 60 outcomes plus no death. Score the
probability that a first gun killer also dies by the horizon, and
that a specific gun killer survives it. These are all-pause scores.
A killer who dies need not have been traded by the victim's team.
The mirror reference normalizes pair kill forecasts for each
potential victim plus a small fallback mass. No realized killer,
victim or timing conditions any held forecast. Spectator only.
"""

import numpy as np
import pandas as pd
from anorthitechain16 import MAIN, SPLITS, TEST, cause, path, targets
from anorthitenet16 import path as original
from axinitepair16 import J
from axiniteprice16 import OUT, bootstrap, common, counts, data, development, prices, read
from tourmaliniteprice16 import joint


def labels(z):
    first = targets(z)
    killer = cause(z)
    k = J[first.clip(0, 9), killer.clip(0, 4)]
    proper = (first < 10) & (killer < 5)
    pair = np.where(first == 10, 60, 6 * first + killer)
    loss = z["ten_y"][np.arange(len(first)), k, 2].astype(bool)
    return dict(
        first=np.eye(11)[first],
        event=np.eye(61)[pair],
        loss=proper & loss,
        safe=np.eye(11)[np.where(proper & ~loss, k, 10)],
        cause=k,
        gun=proper,
    )


def pathway(p):
    n = p.shape[1]
    first = p[:, :, :11]
    after = p[:, :, 11:111].reshape(len(p), n, 10, 10)[:, :, np.arange(10)[:, None], J]
    if p.shape[-1] == 412:
        shooter = p[:, :, 352:].reshape(len(p), n, 10, 6)
    else:
        f = p[:, :, 352:].reshape(len(p), n, 2, 5, 5, 6)[..., 2]
        guess = f[:, :, ::-1].transpose(0, 1, 2, 4, 3).reshape(len(p), n, 10, 5)
        shooter = np.pad(guess, ((0, 0), (0, 0), (0, 0), (0, 1)), constant_values=0.005)
        shooter = shooter / shooter.sum(3, keepdims=True)
    pair = first[:, :, :10, None] * shooter
    event = np.c_[pair.mean(0).reshape(n, 60), first[:, :, 10].mean(0)]
    loss = (pair[..., :5] * after).sum((2, 3)).mean(0)
    safe = (pair[..., :5] * (1 - after)).mean(0).reshape(n, 2, 5, 5)[:, ::-1].sum(2).reshape(n, 10)
    np.testing.assert_allclose(event.sum(1), 1, atol=2e-6)
    np.testing.assert_allclose(loss + safe.sum(1), pair[..., :5].sum((2, 3)).mean(0), atol=2e-6)
    return dict(first=first.mean(0), event=event, loss=loss, safe=np.c_[safe, 1 - safe.sum(1)])


def main():
    z = data()
    y = labels(z)
    d = development()[0]
    living = z["ten_live"]
    truth = counts(living, z["ten_y"][:, :, 2].astype(float), z["side"])
    y.update(counts=truth, win=z["win"], death=z["ten_y"][:, :, 2])
    stat = bootstrap(d, z["r"])
    rows = []
    for s in SPLITS:
        direct, price = prices(z, s, common(z))
        models = {"direct": {"win": (direct - z["win"]) ** 2}}
        for k in ("mirror",) + MAIN + (TEST if s == "strict" else ()):
            p = read(z, (original if k == "mirror" else path)(s, k))
            q, death, _ = joint(z, p)
            out = pathway(p)
            out.update(counts=q, win=price(q), death=death)
            costs = {}
            for task, value in out.items():
                err = (value - y[task]) ** 2
                if task == "death":
                    err = err.sum(1) / living.sum(1)
                elif err.ndim == 2:
                    err = err.sum(1)
                costs[task] = err
            models[k] = costs
        for key in ("chain", "factor", "pressure"):
            for k, obj in models.items():
                if key == k or (key != "chain" and k not in ("mirror", "factor")):
                    continue
                for task, b in obj.items():
                    a = models[key][task]
                    rows.append(
                        dict(
                            split=s, model=key, ref=k, task=task, n=len(a), score=a.mean(), base=b.mean(), **stat(b - a)
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anorthitescore.csv", index=False, float_format="%.10f")
    print(df.query("ref=='mirror' and model=='chain' and task=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
