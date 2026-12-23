"""Score joint and conditional transitions and the winner adjustment separately."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalinehybrid16 import MODES, SPLITS, path
from crocoiteeuclaseopalineprice16 import OUT, PRICE, TAIL, load, losses, prices, score, shift, units
from crocoiteeuclaseopalinerace16 import events, truth
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    t = z["t"][b["s"]]
    q, p = np.where(b["alive"])
    y = b["y"].any(2).astype(float)
    labels, times, valid = truth(b)
    target = np.eye(11)[labels]
    obs = events(np.repeat(target[:, None], 4, axis=1))[:, 0]
    count = y.reshape(-1, 2, 5).sum(2).astype(int) @ np.array([6, 1])
    all0 = units(dict(r=ids), r, dict(all=r >= 0))
    people = units(dict(r=ids), r[q], dict(players=q >= 0))
    untied = units(dict(r=ids), r, dict(untied=valid))
    rows = []
    calls = []
    with np.load(path("hybrid")) as f, np.load(TAIL) as tail, np.load(PRICE) as price:
        for split in SPLITS:
            k = split + "_"
            table = prices(b, price, k)
            base = (f[k + "base"][:, 10:] * table).sum(1)
            costs = {}
            player = {}
            order = {}
            for name in MODES:
                a = f[k + name]
                pmf = a[:, 10:]
                pred = (pmf * table).sum(1)
                cap = shift(tail[k + "cap"], pred, base, 1)
                player[name] = losses(y[q, p], a[q, p])
                costs[name] = np.c_[
                    ((pmf - np.eye(36)[count]) ** 2).sum(1), losses(b["win"], pred), losses(b["win"], cap)
                ]
                law = f[k + name + "_order"]
                ev = events(law)[:, -1]
                order[name] = np.c_[
                    ((law[:, -1] - target) ** 2).sum(1),
                    -np.log((law[:, -1] * target).sum(1).clip(1e-12)),
                    (ev - obs) ** 2,
                ]
                if name not in ("base", "common", "both", "gradient", "return", "context"):
                    continue
                victim = a[:, :10].argmax(1)
                ix = np.arange(len(r))
                for panel, prob, label, lag, cuts in [
                    ("trade", ev[:, 2], obs[:, 2] > 0, times[:, 1], (0.05, 0.1, 0.15, 0.2)),
                    ("victim", a[ix, victim], y[ix, victim] > 0, b["lag"][ix, victim], (0.45, 0.65, 0.8)),
                ]:
                    for cut in cuts:
                        flag = first(r, t, prob >= cut, prob)
                        use = flag[valid[flag]] if panel == "trade" else flag
                        if not len(use):
                            continue
                        hit = use[label[use]]
                        miss = use[~label[use]]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                target=panel,
                                cut=cut,
                                total=len(ids),
                                flags=len(flag),
                                ties=len(flag) - len(use),
                                mean=prob[use].mean(),
                                hits=len(hit),
                                false=len(miss),
                                median_ms=np.median(lag[hit]) * 1000 / 64 if len(hit) else np.nan,
                                over_half=(lag[hit] > 32).sum(),
                            )
                        )
                        if name == "return" and split == "strict" and cut in (0.15, 0.65):
                            for pool in (hit, miss):
                                for h in pool[:2]:
                                    print(
                                        panel,
                                        ids[r[h]],
                                        t[h],
                                        victim[h],
                                        prob[h],
                                        label[h],
                                        lag[h],
                                        times[h, :2],
                                        labels[h],
                                    )
            for ref in ("base", "common", "gradient", "return"):
                score(rows, d, people, split, "mix", player, ["death", "log"], ref)
                score(rows, d, all0, split, "mix", costs, ["counts", "priced", "price_log", "win", "nll"], ref)
                score(
                    rows,
                    d,
                    untied,
                    split,
                    "mix",
                    order,
                    ["joint", "joint_log", "first", "second", "reply", "streak", "both"],
                    ref,
                )
            print(split)
    for stem, records in dict(result=rows, calls=calls).items():
        pd.DataFrame(records).to_csv(
            OUT / ("crocoiteeuclaseopaline" + stem + ".csv"), index=False, float_format="%.10f"
        )


if __name__ == "__main__":
    main()
