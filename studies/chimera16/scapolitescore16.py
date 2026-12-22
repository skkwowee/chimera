"""Scapolite. Who trades the first killer?

Strict development primary is the summed Brier of ten possible
traders and none. Compare a learned response to allocating the
previous model's predicted first killer loss to helpers in proportion
to their kill forecasts. Preserve the first victim and killer
distribution when evaluating substitutions. Include all pauses
regardless of whether any death follows. Conditional top picks are
a separate diagnostic only. No player-facing use.
"""

import numpy as np
import pandas as pd
from anorthitecalls16 import pairprob
from anorthitechain16 import path as prior
from anorthitenet16 import path as orig
from anorthitescore16 import labels, pathway
from anorthitetrade16 import assign, truth
from axiniteprice16 import OUT, bootstrap, common, counts, data, development, interactions, prices, read
from scapolitenet16 import MAIN, SPLITS, TEST, cause, path, response, targets
from tourmaliniteprice16 import joint


def forecast(p):
    n = p.shape[1]
    triple = p[:, :, 422:].mean(0).reshape(n, 10, 5, 5)
    assert not triple[:, np.arange(10), :, np.arange(10) % 5].any()
    assert np.all(triple.sum(3) <= pairprob(p[:, :, :412])["event"] + 1e-6)
    return triple


def complete(x):
    f = x.reshape(len(x), -1)
    assert f.min() >= 0 and f.sum(1).max() < 1 + 1e-6
    return np.c_[f, 1 - f.sum(1)]


def marginal(t):
    return complete(t.reshape(len(t), 2, 5, 5, 5).sum((2, 3)).reshape(len(t), 10))


def outcomes(z):
    i = targets(z)
    j = cause(z)
    k = response(z)
    triple = np.zeros((len(i), 10, 5, 5))
    r = np.flatnonzero(k < 5)
    triple[r, i[r], j[r], k[r]] = 1
    np.testing.assert_array_equal(marginal(triple), truth(z))
    return triple


def allocate(z, mass, p):
    # P(responder | victim, killer, a gun trade occurs).
    w = p.reshape(-1, 2, 5, 5).transpose(0, 1, 3, 2)[:, :, None, :, :]
    live = z["ten_live"].reshape(-1, 2, 1, 1, 5)
    m = (1 - np.eye(5))[None, None, :, None, :]
    scores = w * m * live
    t = (scores / scores.sum(4, keepdims=True).clip(1e-12)).reshape(-1, 10, 5, 5) * mass[..., None]
    np.testing.assert_allclose(marginal(t), assign(z, mass, p), atol=1.0e-6)
    return t


def comparison(z, s):
    loss = pairprob(read(z, prior(s, "chain")))["loss"]
    f = interactions(z, read(z, orig(s, "mirror")))
    return {k: allocate(z, loss, f[..., j]) for k, j in [("weighted", 2), ("rare", 4), ("hit", 1)]}


def main():
    z = data()
    t = outcomes(z)
    live = z["ten_live"]
    states = counts(live, z["ten_y"][:, :, 2].astype(float), z["side"])
    y = labels(z)
    y.update(trader=marginal(t), triple=complete(t), counts=states, win=z["win"], any=t.sum((1, 2, 3)))
    d = development()[0]
    active = y["any"] > 0
    stat = bootstrap(d, z["r"])
    sub = bootstrap(d, z["r"][active])
    rows = []
    for s in SPLITS:
        direct, rate = prices(z, s, common(z))
        models = {"direct": dict(win=direct)}
        old = comparison(z, s)
        for k in MAIN + (TEST if s == "strict" else ()):
            p = read(z, path(s, k))
            obj = pathway(p[:, :, :412])
            obj["counts"] = joint(z, p)[0]
            obj["win"] = rate(obj["counts"])
            models[k] = obj
            tr = forecast(p)
            np.testing.assert_allclose(marginal(tr)[:, :10], p[:, :, 412:422].mean(0), atol=1e-6)
            assert not marginal(tr)[:, :10][~live].any()
            old[k] = tr
        for k, tr in old.items():
            models.setdefault(k, {}).update(trader=marginal(tr), triple=complete(tr), any=tr.sum((1, 2, 3)))
        for key in ("coupled", "kill"):
            for k, ref in models.items():
                if key == k or (key == "kill" and k not in ("weighted", "plain")):
                    continue
                for task, v in ref.items():
                    a = models[key][task]
                    err = (a - y[task]) ** 2
                    ctrl = (v - y[task]) ** 2
                    if err.ndim == 2:
                        err, ctrl = err.sum(1), ctrl.sum(1)
                    rows.append(
                        dict(
                            split=s,
                            model=key,
                            ref=k,
                            task=task,
                            n=len(a),
                            score=err.mean(),
                            base=ctrl.mean(),
                            **stat(ctrl - err),
                        )
                    )
                    if task == "trader":
                        hit = [(w[active, :10].argmax(1) == y[task][active].argmax(1)).astype(float) for w in (a, v)]
                        rows.append(
                            dict(
                                split=s,
                                model=key,
                                ref=k,
                                task="accuracy",
                                n=active.sum(),
                                score=hit[0].mean(),
                                base=hit[1].mean(),
                                **sub(hit[0] - hit[1]),
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scapolitescore.csv", index=False, float_format="%.10f")
    print(df.query("model=='coupled' and ref=='weighted' and task=='trader'").to_string(index=False))


if __name__ == "__main__":
    main()
