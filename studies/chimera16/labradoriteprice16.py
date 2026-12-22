"""Labradorite. Does forecast site presence refine the same count prices?

Spectator only. Train prices on realized development outcomes inside
each refit. Average over held count laws, never realized counts. For
single endpoints integrate their complete conditional distributions.
For Full, average secondary terms on log odds within a count branch
while integrating primary site categories exactly. This approximates
the association between objectives and a win. It is not an intervention.
Compare a direct graph and identical logistic count baseline, Jasper
Space and the previous Kyanite plant model.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from jasperprice16 import bootstrap, development, read
from kyaniteprice16 import ledger, logistic, scale
from labradoritecontrol16 import MAIN, OUT, SPLITS, TEST, branches, labels, load, path, prior
from scipy.special import expit
from sumacbuy16 import evaluate


def law(z, s, modes):
    ally = np.arange(10)[None, :] // 5 == z["side"][:, None]
    x = ledger(z, ally, True)
    step = branches()
    field = np.eye(4, dtype="f")[labels(z)]
    baseline = np.zeros((len(x), 36), "f")
    wgt = np.zeros((len(x), 4, 4), "f")
    sign = 1 - 2 * z["side"].astype("f")
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        base = scale(x, tr)(x)
        events = (field[tr] * np.array(modes, dtype="f")[None, :, None]).reshape(tr.sum(), 16) * 2
        u = np.c_[base[tr], step[z["end"][tr]] * 4, events, events * sign[tr, None]]
        w = logistic(u, z["win"][tr].astype("f"))
        baseline[te] = (base[te] @ w[:-39])[:, None] + (step @ w[-39:-32] * 4)[None]
        wgt[te] = ((w[-32:-16] + sign[te, None] * w[-16:]) * 2).reshape(-1, 4, 4) * np.array(modes)[None, :, None]
    return baseline, wgt


def forecast(p, x, t, j):
    b, w = t
    logits = b.copy()
    main = 0 if j is None else j
    for h in range(4):
        if h != main:
            logits += np.einsum("nij,nj->ni", x[:, :, h], w[:, h])
    score = expit(logits[:, :, None] + w[:, None, main])
    return (score * x[:, :, main] * p[:, :, None]).sum((1, 2))


def main():
    z = load()
    d = development()[0].iloc[z["r"]].reset_index(drop=True)
    stat = bootstrap(d, np.arange(len(d)))
    rows = []
    truth = np.eye(4)[labels(z)]
    fields = ("primary", "alternate", "trade", "carrier")
    firsts = first(z["r"], z["tick"], np.zeros(len(d)), np.ones(len(d), bool))
    for s in SPLITS:
        p = z["branch_" + s]
        card = law(z, s, [1, 1, 1, 1])
        bank = {}
        for model, keys in [("jasperposition", ("space", "count")), ("kyaniteprice", ("count", "plant", "bare"))]:
            with np.load(OUT / f"{model}-{s}-local.npz") as f:
                for col in ("r", "tick", "v"):
                    np.testing.assert_array_equal(z[col], f[col])
                for name in keys:
                    bank[model + "_" + name] = f[name]
        dist = {}
        for key in MAIN + (TEST if s == "strict" else ()) + ("kinematic",):
            if key == "kinematic":
                x = np.exp(prior(z, "zone")).reshape(-1, 36, 4, 4)
            else:
                f = read(z, path(s, key))
                bank["direct_only" if key == "direct" else "head_" + key] = f[:, -1]
                if key == "direct":
                    continue
                x = f[:, :576].reshape(-1, 36, 4, 4)
            q = (p[:, :, None, None] * x).sum(1)
            np.testing.assert_allclose(q.sum(2), 1, atol=3e-6)
            dist[key] = q
            bank[key] = forecast(p, x, card, None)
            if key == "zone":
                for j, name in enumerate(fields):
                    bank["only_" + name] = forecast(p, x, law(z, s, np.eye(4)[j]), j)
                bank["sites"] = forecast(p, x, law(z, s, [1, 1, 0, 0]), None)
                prior_mean = np.broadcast_to(q[:, None], x.shape)
                bank["separate"] = forecast(p, prior_mean, card, None)
        for key, q in dist.items():
            if key == "zone":
                continue
            for j, name in enumerate(fields):
                b = ((truth[:, j] - dist["zone"][:, j]) ** 2).sum(1)
                a = ((truth[:, j] - q[:, j]) ** 2).sum(1)
                rows.append(
                    dict(
                        split=s,
                        policy="spectator",
                        scope="all",
                        task=name,
                        model="zone",
                        ref=key,
                        n=len(d),
                        base=a.mean(),
                        score=b.mean(),
                        **stat(a - b),
                    )
                )
        for scope, m in dict(
            all=np.ones(len(d), bool),
            first=np.isin(np.arange(len(d)), firsts),
            known=z["matched"],
            close=z["location"][:, :5, 4].any(1),
        ).items():
            if s != "strict" and scope != "all":
                continue
            tests = [
                (k, "zone")
                for k in bank
                if k != "zone"
                and (scope == "all" or k in ("kyaniteprice_count", "jasperposition_space", "direct_only"))
            ]
            tests.extend([("kyaniteprice_count", "only_" + name) for name in fields])
            evaluate(
                rows,
                s,
                "spectator",
                scope,
                d[m],
                z["win"][m].astype(float),
                {k: v[m] for k, v in bank.items()},
                tests,
                np.ones(m.sum()),
            )
        np.savez(
            OUT / f"labradoriteprice-{s}-local.npz",
            r=z["r"],
            tick=z["tick"],
            v=z["v"],
            control=dist["zone"],
            geo=dist["kinematic"],
            **bank,
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "labradoriteprice.csv", index=False, float_format="%.10f")
    print(
        out.query(
            "split=='strict' and ref in ('kinematic','kyaniteprice_count','jasperposition_space','direct_only')"
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
