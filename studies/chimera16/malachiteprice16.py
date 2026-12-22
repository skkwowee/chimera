"""Malachite. Common conversion prices across spectator clock updates.

All models forecast the same two seconds after +32 on the same rows.
Frozen combines injury-time count forecasts and injury-time prices.
Start uses those forecasts with the same +32 material ledger as Now.
The hybrid products exchange just one set of player risks between
independent laws and do not estimate effects of changing a player's
behavior. Standardize and price separately within each training fold.
"""

import numpy as np
import pandas as pd
from citrinevalue16 import logistic, scale
from jasperprice16 import bootstrap, counts, development, independent, joint, read
from malachitenet16 import MAIN, OUT, SPLITS, TEST, at, features, load, path, targets
from scipy.special import expit


def price(z, s, y, ally, h):
    t = at(z, h)
    live = z["ten_live"]
    hp, armor, gear = t["ten_x"][:, -1, :, 5:8].transpose(2, 0, 1)
    item = np.stack([hp, armor, gear, gear >= 3200, hp <= 40, np.ones_like(hp)], 2)

    def pool(v):
        return np.concatenate([(v * (a & live)[:, :, None]).sum(1) for a in (ally, ~ally)], 1)

    ledger = np.c_[t["public"], pool(item)]
    direct = np.c_[ledger, pool(features(z, "now" if h == 32 else "start")[0])]
    a, b = np.indices((6, 6)).reshape(2, -1)
    state = np.c_[
        a, b, a - b, (a - b) / (a + b + 1), np.log((a + 0.4) / (b + 0.4)), a == 0, b == 0, a == 1, b == 1
    ].astype("f")
    truth = counts(live, y[:, :, 2], z["side"])
    code = truth.argmax(1)
    win = z["win"].astype("f")
    card = np.zeros((len(win), 36))
    stock = np.zeros(len(win))
    pooled = np.zeros(len(win))
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        x = scale(ledger, tr)(ledger)
        u = scale(direct, tr)(direct)
        w = logistic(np.c_[x[tr], 2 * state[code[tr]]], win[tr])
        card[te] = expit((x[te] @ w[:-9])[:, None] + 2 * (state @ w[-9:])[None, :])
        stock[te] = expit(x[te] @ logistic(x[tr], win[tr]))
        pooled[te] = expit(u[te] @ logistic(u[tr], win[tr]))
    return truth, card, dict(stock=stock, pooled=pooled)


def main():
    z = load()
    y = z["ten_y"].astype(float)
    live = z["ten_live"]
    ally = np.arange(10)[None, :] // 5 == z["side"][:, None]
    stat = bootstrap(development()[0], z["r"])
    pair = (np.arange(10) == z["v"][:, None]) | (np.arange(10) == z["ten_k"][:, None])
    start = (live & ally).sum(1)
    other = (live & ~ally).sum(1)
    a, b = np.indices((6, 6)).reshape(2, -1)
    first = np.eye(11)[targets(z)]
    print("ties", (((z["ten_death"] == z["ten_death"].min(1)[:, None]).sum(1) > 1) & (first[:, 10] == 0)).sum())
    rows = []
    for s in SPLITS:
        truth, roll, bank = price(z, s, y, ally, 32)
        _, old, first_bank = price(z, s, y, ally, 0)
        bank.update({"initial_" + k: v for k, v in first_bank.items()})
        results = {}
        agents = {}

        def add(k, q, d, prob, truth=truth, results=results, agents=agents, bank=bank, roll=roll):
            score = dict(counts=((truth - q) ** 2).sum(1), exact=-np.log(prob.clip(min=1e-10)))
            for key, mask in dict(death=live, pair=pair, rest=live & ~pair).items():
                score[key] = (((y[:, :, 2] - d) ** 2) * mask).sum(1) / mask.sum(1)
            for key, m in dict(
                both=(start[:, None] > a) & (other[:, None] > b),
                multi=(start + other)[:, None] >= a + b + 2,
                equal=(start[:, None] > a) & ((start - other)[:, None] == a - b),
                wipe=(a == 0) | (b == 0),
            ).items():
                score[key] = (((truth - q) * m).sum(1)) ** 2
            results[k] = score
            agents[k] = d
            bank[k] = (roll * q).sum(1)

        for k in MAIN + (TEST if s == "strict" else ()):
            p = read(z, path(s, k))
            add(k, *joint(z, p))
            if k != "reverse":
                results[k]["first"] = ((first - p[:, :, :11].mean(0)) ** 2).sum(1)
            if k == "now":
                add("product", *independent(z, agents[k]))
                bank["head"] = p[:, :, -1].mean(0)
            if k == "start":
                bank["frozen"] = (old * joint(z, p)[0]).sum(1)
                add("old_product", *independent(z, agents["start"]))
        for key, sel in [("duel", pair), ("outside", ~pair)]:
            add(key, *independent(z, np.where(sel, agents["now"], agents["start"])))
        for k, p in bank.items():
            results.setdefault(k, {})["win"] = (p - z["win"]) ** 2
        for k, items in results.items():
            if k == "now":
                continue
            for name, v in items.items():
                bscore = results["now"][name]
                rows.append(
                    dict(split=s, ref=k, metric=name, n=len(v), base=v.mean(), score=bscore.mean(), **stat(v - bscore))
                )
        for k in ("old_product", "duel", "outside"):
            for name in ("counts", "win", "death"):
                a1, a2 = results[k][name], results["product"][name]
                rows.append(
                    dict(
                        split=s,
                        ref=k,
                        metric="product_" + name,
                        n=len(a1),
                        base=a1.mean(),
                        score=a2.mean(),
                        **stat(a1 - a2),
                    )
                )
        np.savez(OUT / f"malachiteprice-{s}-local.npz", r=z["r"], tick=z["tick"], v=z["v"], roll=roll, **bank)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "malachiteprice.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and metric=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
