"""Nephrite. Price the exact distribution of surviving rosters.

Spectator only. Integrate all 1024 subsets under the first-loss law
with a check against the 36-state count marginal. Apply forecast HP
loss among survivors before the sigmoid. Retained assets refer to
the +32 inventory of projected survivors. No pickup forecast.
"""

import numpy as np
import pandas as pd
from citrinevalue16 import logistic, scale
from ilmeniteten16 import indices
from jasperposition16 import subset
from jasperprice16 import bootstrap, counts, development, joint, read
from nephritegear16 import MAIN, OUT, SPLITS, TEST, at, fraction, load, path
from scipy.special import expit
from sumacbuy16 import evaluate


def law(z, p, ally, table, death):
    bits = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype("f")
    mask = np.c_[np.repeat(bits, 32, axis=0), np.tile(bits, (32, 1))]
    total = np.zeros((len(ally), 1024), "f")
    for seed in p.astype("f"):
        later = seed[:, 11:111].reshape(-1, 10, 2, 5)
        q = np.ones((*later.shape[:3], 32), "f")
        for j in range(5):
            u = later[:, :, :, j, None]
            q *= np.where(bits[:, j], u, 1 - u)
        total.reshape(-1, 32, 32)[:] += (q[:, :, 0] * seed[:, :10, None]).transpose(0, 2, 1) @ q[:, :, 1]
        total[:, 0] += seed[:, 10]
    total /= len(p)
    np.testing.assert_allclose(total.sum(1), 1, atol=3e-6)
    np.testing.assert_allclose(total @ mask, death, atol=4e-6)
    code = subset(z, ally, mask)
    marginal = np.zeros_like(table)
    np.add.at(marginal, (np.arange(len(ally))[:, None], code), total)
    np.testing.assert_allclose(marginal, table, atol=3e-6)
    return total, mask, code


def assets(z, wear, kit):
    hp, armor, gear = at(z, 32)["ten_x"][:, -1, :, 5:8].transpose(2, 0, 1)
    return np.stack(
        [
            hp * (1 - wear) / 100,
            armor / 100,
            gear / 4000,
            kit[:, :, 5] + kit[:, :, 7],
            kit[:, :, 9],
            kit[:, :, 0],
            kit[:, :, 1],
            kit[:, :, 11],
            kit[:, :, 12],
            kit[:, :, 16],
        ],
        2,
    ).astype("f")


def prices(z, s, ally, future):
    live = z["ten_live"]
    survive = live & ~z["ten_y"][:, :, 2]

    def pool(v, m):
        return np.concatenate([(v * (m & side)[:, :, None]).sum(1) for side in (ally, ~ally)], 1)

    kit = z["kit32"]
    start = assets(z, 0, kit)
    y = z["win"].astype("f")
    a, b = np.indices((6, 6)).reshape(2, -1)
    code = (survive & ally).sum(1) * 6 + (survive & ~ally).sum(1)
    state = np.c_[
        a, b, a - b, (a - b) / (a + b + 1), np.log((a + 0.4) / (b + 0.4)), a == 0, b == 0, a == 1, b == 1
    ].astype("f")
    now = at(z, 32)
    hp, armor, gear = now["ten_x"][:, -1, :, 5:8].transpose(2, 0, 1)
    ledger = np.c_[now["public"], pool(np.stack([hp, armor, gear, gear >= 3200, hp <= 40, np.ones_like(hp)], 2), live)]
    add = pool(start[:, :, 3:], live)
    terminal = pool(assets(z, future, kit), survive)
    for mode in ("old", "count", "health", "guns", "ready", "full", "heavy"):
        base = np.c_[ledger, add * (mode != "old")]
        keep = np.zeros(10, "f")
        if mode == "health":
            keep[0] = 1
        if mode == "guns":
            keep[2:5] = 1
        if mode == "ready":
            keep[-1] = 1
        if mode in ("full", "heavy"):
            keep[:] = 1
        use = np.tile(keep, 2) * (4 if mode == "heavy" else 2)
        price = np.zeros((len(live), 36), "f")
        coef = np.zeros((len(live), 20), "f")
        for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
            x = scale(base, tr)(base)
            w = logistic(np.c_[x[tr], state[code[tr]] * 2, terminal[tr] * use], y[tr])
            price[te] = (x[te] @ w[:-29])[:, None] + 2 * (state @ w[-29:-20])[None]
            coef[te] = w[-20:] * use
        yield mode, price, coef


def convert(z, s, p, q, death, ally, future):
    law0, mask, code = law(z, p, ally, q, death)
    kit = z["kit32"]
    age = p[:, :, 111:121].mean(0)
    live = z["ten_live"]
    output = {}
    for mode, price, w in prices(z, s, ally, future):
        if mode in ("old", "count"):
            output[mode] = (q * expit(price)).sum(1)
            continue
        weight = np.where(ally[..., None], w[:, None, :10], w[:, None, 10:])
        for k, wear, inv in [(mode, age, kit)] + (
            [("held", 0, kit), ("rotate", age, kit[np.arange(len(live))[:, None], indices(live)])]
            if mode == "full"
            else []
        ):
            value = (weight * assets(z, wear, inv)).sum(2) * live
            card = price[np.arange(len(code))[:, None], code] + value @ (1 - mask).T
            output[k] = (expit(card) * law0).sum(1)
    return output


def main():
    z = load()
    live = z["ten_live"]
    ally = np.arange(10)[None, :] // 5 == z["side"][:, None]
    wear = fraction(z)
    d = development()[0].iloc[z["r"]].reset_index(drop=True)
    stat = bootstrap(d, np.arange(len(d)))
    truth = counts(live, z["ten_y"][:, :, 2].astype(float), z["side"])
    rows = []
    for s in SPLITS:
        with np.load(OUT / f"malachiteprice-{s}-local.npz") as f:
            for col in ("r", "tick", "v"):
                np.testing.assert_array_equal(z[col], f[col])
            bank = {"malachite": f["now"], "stock": f["stock"]}
            roll = f["roll"]
        scores = {}
        for k in MAIN + (TEST if s == "strict" else ()):
            p = read(z, path(s, k))
            if k == "direct":
                bank["direct"] = p[:, :, -1].mean(0)
                continue
            q, death, prob = joint(z, p)
            bank["hazard_" + k] = (q * roll).sum(1)
            hp = at(z, 32)["ten_x"][:, -1, :, 5] / 100
            stay = live & ~z["ten_y"][:, :, 2]
            remain = hp * stay * (1 - wear)
            expected = hp * (1 - death) * (1 - p[:, :, 111:121].mean(0)) * live
            scores[k] = dict(
                counts=((q - truth) ** 2).sum(1),
                death=(((death - z["ten_y"][:, :, 2]) ** 2) * live).sum(1) / live.sum(1),
                exact=-np.log(prob.clip(min=1.0e-10)),
            )
            if k != "nohp":
                scores[k]["remaining"] = ((remain - expected) ** 2).sum(1) / live.sum(1)
            if k == "kit":
                bank.update(convert(z, s, p, q, death, ally, wear))
                np.testing.assert_allclose(bank["old"], bank["hazard_kit"], atol=1.0e-5)
        for k, m in scores.items():
            if k == "kit":
                continue
            for name, a in m.items():
                b = scores["kit"][name]
                rows.append(
                    dict(
                        split=s,
                        policy="spectator",
                        task=name,
                        ref=k,
                        model="kit",
                        scope="all",
                        n=len(d),
                        base=a.mean(),
                        score=b.mean(),
                        **stat(a - b),
                    )
                )
        for scope, m in dict(all=np.ones(len(d), bool), thin=live.reshape(-1, 2, 5).sum(2).min(1) <= 2).items():
            tests = [
                (k, "full")
                for k in bank
                if k != "full" and (scope == "all" or k in ("old", "count", "malachite", "held"))
            ]
            tests.extend([("old", "count"), ("hazard_zero", "hazard_kit"), ("malachite", "count")])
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
        np.savez(OUT / f"nephriteprice-{s}-local.npz", r=z["r"], tick=z["tick"], v=z["v"], **bank)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "nephriteprice.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all' and ref in ('count','old','malachite')").to_string(index=False))


if __name__ == "__main__":
    main()
