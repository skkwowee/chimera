"""Does retaining gear project the next buy and the next CT win?

Average over the possible number of players above 2,000 equipment value
at the next round start, before the freeze ends. This assumes conditional
independence across the ten player forecasts. Both teams keep their sides.
Use postplant inputs only, with realized gear counts in training only.
The next round winner is a noisy economic endpoint. Development only.
"""

import numpy as np
import pandas as pd
from fusegear16 import inputs
from fuserisk16 import counts, sets
from fusevalue16 import value
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from recoverrace16 import binary


def design():
    r, tick, age, live, at, ix, _, base, _, _ = inputs()
    with np.load(OUT / "fusebank-local.npz") as z:
        y = z["win"]
        score, runs = z["score"], z["streak"]
        np.testing.assert_array_equal((r, tick), (z["r"], z["tick"]))
    with np.load(OUT / "fuseload-labels-local.npz") as z:
        opening = z["opening"][ix]
        buy = z["buy"][ix]

    def summary(v):
        return v.reshape(-1, 2, 5).sum(2)

    def diff(v):
        return np.diff(v, axis=1)

    cash = at[:, :, 1]
    price = at[:, :, 2] * live
    current = summary(live)
    money = summary(cash)
    equipment = summary(price)
    hp = summary(at[:, :, 0])
    reserve = summary(cash >= 3000)
    # Include dead players' balances in the economics. Cash received
    # later in this round cannot enter a predictor.
    econ = np.c_[age, diff(score), runs, money, equipment, current, hp, reserve]
    compact = np.c_[age, diff(score), runs, diff(money), diff(equipment), diff(current), diff(hp), diff(reserve)]
    direct = np.c_[econ, base["place"][:, 9:], summary((price > 2000) & live)]
    item = summary(opening[:, :, 2] > 2000)
    cls = item[:, 0] * 6 + item[:, 1]
    values = np.indices((6, 6)).reshape(2, 36).T
    change = np.broadcast_to(np.c_[values, diff(values), values == 0], (len(r), 36, 5))
    gear = summary(buy[:, :, 2])
    rifles = summary((buy[:, :, 3:] > 0).any(2))
    outcomes = dict(buy=gear[:, 1] >= 20000, more=gear[:, 1] > gear[:, 0], rifles=rifles[:, 1] >= 3, win=y)
    return r, tick, age, dict(econ=econ, compact=compact, direct=direct), cls, change, outcomes


def evaluate(d, idx, pred, truth, age, task, split, rows):
    for scope, sel in dict(all=age > 0, first=age == 3, late=age >= 20).items():
        if not sel.any():
            continue
        target = truth[sel]
        diff = setup(d, idx[sel])
        loss = {k: (v[sel] - target) ** 2 for k, v in pred.items()}
        for key, v in pred.items():
            if scope != "all" and key not in (
                "econ",
                "direct",
                "compact",
                "direct_place",
                "econ_place",
                "compact_place",
            ):
                continue
            row = dict(
                split=split,
                scope=scope,
                task=task,
                model=key,
                n=len(target),
                rounds=len(np.unique(idx[sel])),
                rate=target.mean(),
                forecast=v[sel].mean(),
                brier=loss[key].mean(),
            )
            for ref in ("compact", "econ", "direct", "econ_econ", "econ_place"):
                row.update({ref + "_" + k: w for k, w in diff(loss[ref] - loss[key]).items()})
            rows.append(row)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, age, base, cls, change, outcomes = design()
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        groups = list(sets(d, n, r, split))
        with np.load(OUT / f"fusegear-{split}-local.npz") as z:
            np.testing.assert_array_equal((idx, tick[use]), (z["r"], z["tick"]))
            mass = {k: counts(z[k][:, :, 0]) for k in ("econ", "place", "move", "full")}
        saved = {}
        for task, label in outcomes.items():
            pred = {}
            for key, x in base.items():
                plain = np.full(len(r), np.nan)
                panel = np.full((len(r), 36), np.nan)
                for a, b in groups:
                    plain[b] = binary(x, label, a, b)
                    panel[b] = value(x, change, label, cls, a, b)
                pred[key] = plain[use]
                for name, m in mass.items():
                    pred[key + "_" + name] = (m * panel[use]).sum(1)
            assert all(np.isfinite(v).all() for v in pred.values())
            saved.update({task + "_" + k: v for k, v in pred.items()})
            evaluate(d, idx, pred, label[use], age[use], task, split, rows)
        np.savez_compressed(OUT / f"fusefund-{split}-local.npz", r=idx, tick=tick[use], **saved)
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusefund.csv", index=False)
    print(
        out.query("scope=='all' and model=='econ_place'")[
            [
                "split",
                "task",
                "rate",
                "brier",
                "econ_gain",
                "econ_low",
                "econ_high",
                "econ_econ_gain",
                "econ_econ_low",
                "econ_econ_high",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
