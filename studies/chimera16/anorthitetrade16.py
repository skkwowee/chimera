"""Anorthite. Can we name the third player in a trade?

The first gun killer must be killed at a strictly later tick by
a teammate of the first victim, within this same two-second window.
Predict a distribution over the ten possible traders plus none.
Use the first-pair subsequent loss probability as a proxy for trade
mass. For each possible victim and killer allocate this mass across
the other living allies, normalizing their pair trade forecasts.
If no ally remains, send the mass to none. All estimates precede
any observation of the first death. Same split joins verified.
Conditional top-one rates describe only realized trades.
"""

import numpy as np
import pandas as pd
from anorthitecalls16 import pairprob
from anorthitenet16 import SPLITS
from anorthitescore16 import OUT, bootstrap, data, development, labels, original, path, read
from axinitenet16 import path as older
from axiniteprice16 import interactions


def truth(z):
    y = labels(z)
    k = y["cause"]
    r = np.arange(len(k))
    dt = z["ten_death"].min(1)
    killed = z["frag"][r, :, k % 5]
    hit = (
        (np.arange(10)[None, :] // 5 != k[:, None] // 5) & (killed > dt[:, None]) & (killed <= 128) & y["gun"][:, None]
    )
    assert hit.sum(1).max() <= 1
    return np.eye(11)[np.where(hit.any(1), hit.argmax(1), 10)]


def assign(z, mass, p):
    # victim i, opponent j, trader k
    slot = np.arange(10)
    alive = z["ten_live"]
    other = (slot[:, None] // 5 == slot[None, :] // 5) & (slot[:, None] != slot[None, :])
    w = other[None, :, None, :] * alive[:, None, None, :] * p.transpose(0, 2, 1)[:, None, :, :]
    weight = w / w.sum(3, keepdims=True).clip(1e-12)
    prob = (weight * mass[..., None]).sum((1, 2))
    assert (prob.sum(1) <= 1 + 1e-6).all()
    return np.c_[prob, 1 - prob.sum(1)]


def main():
    z = data()
    y = truth(z)
    active = y[:, -1] == 0
    stats = bootstrap(development()[0], z["r"])
    each = bootstrap(development()[0], z["r"][active])
    rows = []
    for s in SPLITS:
        loss = pairprob(read(z, path(s, "chain")))["loss"]
        f = interactions(z, read(z, original(s, "mirror")))
        prior = interactions(z, read(z, older(s, "flat")))
        inputs = dict(
            trade=f[..., 4],
            kill=f[..., 2],
            damage=f[..., 1],
            safe=f[..., 5],
            flat=prior[..., 4],
            uniform=np.ones_like(f[..., 4]),
        )
        choices = {k: assign(z, loss, v) for k, v in inputs.items()}
        base = choices["trade"]
        for k, p in choices.items():
            if k == "trade":
                continue
            np.testing.assert_allclose(p[:, -1], base[:, -1], atol=1.0e-7)
            for task in ("brier", "accuracy"):
                if task == "brier":
                    a, b = [((q - y) ** 2).sum(1) for q in (base, p)]
                    test = stats(b - a)
                else:
                    a, b = [(q[active, :10].argmax(1) == y[active].argmax(1)).astype(float) for q in (base, p)]
                    test = each(a - b)
                rows.append(
                    dict(
                        split=s,
                        task=task,
                        model="trade",
                        ref=k,
                        n=len(a),
                        events=active.sum(),
                        expected=(1 - base[:, -1]).sum(),
                        score=a.mean(),
                        base=b.mean(),
                        **test,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anorthitetrade.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and ref in ['kill','uniform']").to_string(index=False))


if __name__ == "__main__":
    main()
