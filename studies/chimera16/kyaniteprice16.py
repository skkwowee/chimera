"""Kyanite. Does forecasting objective timing improve winner forecasts?

Spectator only. Compare integrating the conditional plant clock
with identical casualty pricing omitting the plant terms. Inputs
include equipment, site context and C4 inventory status at injury
where known. Use exactly the same held casualty probabilities for
all clock comparisons. Fit prices on training labels only. Average
the predicted round probability over 36 rosters by size and four
completion windows. Postplant pauses use the observed status. Keep
already planted clocks in win scores, exclude from timing scores.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from jasperposition16 import columns, logistic, scale
from jasperprice16 import bootstrap, development, read
from kyaniteplant16 import MAIN, OUT, SPLITS, TEST, branches, load, path
from scipy.special import expit
from sumacbuy16 import evaluate


def ledger(z, ally, status=True):
    x = columns(z, ally, "space")
    if not status:
        return x
    v = z["inventory"]
    carry = v[:, :, 0]
    access = (carry[:, :, None] * z["available"]).sum(1)
    active = v[:, :, 2].any(1)
    zone = v[:, :, 1].any(1)
    sign = 1 - 2 * z["side"]
    present = carry.any(1)
    extras = np.c_[z["matched"], present, active, zone, active & zone, access, access.max(1)]
    return np.c_[x, extras, extras * sign[:, None]]


def law(z, s, ally, info, clock):
    x = ledger(z, ally, info)
    state = branches()
    group = np.eye(4, dtype="f")
    card = np.empty((len(x), 36, 4))
    sign = 1 - 2 * z["side"]
    # The clock can have different values for each side.
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        base = scale(x, tr)(x)
        v = state[z["end"][tr]]
        t = group[z["planted"][tr]] * clock
        u = np.c_[base[tr], v * 4, t * 2, t * sign[tr, None] * 2]
        w = logistic(u, z["win"][tr].astype("f"))
        marginal = base[te] @ w[:-15]
        count = state @ w[-15:-8] * 4
        change = (w[-8:-4] + sign[te, None] * w[-4:]) * 2 * clock
        card[te] = expit(marginal[:, None, None] + count[None, :, None] + change[:, None, :])
    return card


def main():
    z = load()
    ally = np.arange(10)[None, :] // 5 == z["side"][:, None]
    d = development()[0].iloc[z["r"]].reset_index(drop=True)
    rows = []
    y = np.eye(4)[z["planted"]]
    ok = ~z["post"]
    initial = first(z["r"], z["tick"], np.zeros(len(y)), np.ones(len(y), bool))
    for s in SPLITS:
        p = z["branch_" + s]
        card = law(z, s, ally, True, True)
        count = law(z, s, ally, True, False)
        bare = law(z, s, ally, False, False)
        bank = {"count": (p * count[:, :, 0]).sum(1), "bare": (p * bare[:, :, 0]).sum(1)}
        with np.load(OUT / f"jasperposition-{s}-local.npz") as f:
            for k in ("r", "tick", "v"):
                np.testing.assert_array_equal(z[k], f[k])
            for k in ("stock", "space", "count"):
                bank["jasper_" + k] = f[k]
        distributions = {}
        for k in MAIN + (TEST if s == "strict" else ()):
            f = read(z, path(s, k))
            bank["head_" + k] = f[:, -1]
            if k == "direct":
                continue
            clock = f[:, :144].reshape(-1, 36, 4)
            clock[z["post"]] = np.eye(4)[0]
            combined = clock * p[:, :, None]
            np.testing.assert_allclose(combined.sum((1, 2)), 1, atol=2e-6)
            bank[k] = (card * combined).sum((1, 2))
            distributions[k] = combined.sum(1)
            if k == "plant":
                independent = distributions[k][:, None, :] * p[:, :, None]
                bank["independent"] = (card * independent).sum((1, 2))
        for scope, m in dict(
            all=np.ones(len(y), bool),
            first=np.isin(np.arange(len(y)), initial),
            inventory=z["matched"],
            late=z["cost"][:, 11] >= 75,
        ).items():
            if s != "strict" and scope != "all":
                continue
            tests = [
                (k, "plant")
                for k in bank
                if k != "plant" and (scope == "all" or k in ("count", "flat", "jasper_space", "head_direct"))
            ]
            tests.extend([("bare", "count"), ("jasper_space", "count")])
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
        stat = bootstrap(d.reset_index(drop=True), np.flatnonzero(ok))
        for k, q in distributions.items():
            if k == "plant":
                continue
            for name, j in [("clock", 4), ("eight", 2), ("twenty", 3)]:
                r = distributions["plant"]

                def loss(a, y=y, j=j):
                    diff = (a - y)[:, :j]
                    return (diff**2).sum(1) if j == 4 else diff.sum(1) ** 2

                a, b = loss(q)[ok], loss(r)[ok]
                rows.append(
                    dict(
                        split=s,
                        policy="spectator",
                        scope="preplant",
                        task=name,
                        ref=k,
                        model="plant",
                        n=len(a),
                        base=a.mean(),
                        score=b.mean(),
                        **stat(a - b),
                    )
                )
        np.savez(
            OUT / f"kyaniteprice-{s}-local.npz",
            r=z["r"],
            tick=z["tick"],
            v=z["v"],
            time=distributions["plant"],
            without=distributions["missing"],
            **bank,
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "kyaniteprice.csv", index=False, float_format="%.10f")
    print(
        out.query("split=='strict' and scope=='all' and ref in ('count','jasper_space','head_direct')").to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
