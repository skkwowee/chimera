"""Does forecasting the next burst add to direct opening-side win forecasts?"""

import numpy as np
import pandas as pd
from worldrelaypeekshotgate16 import OUT, logistic, sample


def labels(d, actors, *, edges=False):
    stamps = np.full((len(actors), 10), 999)
    result = np.zeros((len(actors), 7), int)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for k, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, src, dst, gun, kind, hp = log[lo:hi].T
        dt = tick - row.tick
        window = (dt > 0) & (dt <= 64) & (gun == 1)
        for l in range(k * 9, k * 9 + 9):
            mine = window & (src == actors[l])
            times = np.unique(dt[mine & (kind == 2)])
            if not len(times):
                continue
            cut = np.flatnonzero(np.diff(times) > 16)
            burst = times[: cut[0] + 1] if len(cut) else times
            opposing = mine & (dst >= 0) & (dst < 10) & (src // 5 != dst // 5) & np.isin(dt, burst)
            hit = opposing & (kind == 0) & (hp > 0)
            np.minimum.at(stamps[l], dst[hit], dt[hit])
            result[l] = [
                len(burst),
                hp[hit].sum(),
                (opposing & (kind == 1)).sum(),
                burst[-1] > 48,
                len(np.unique(dst[hit])),
                dt[hit].min(initial=999),
                dt[opposing & (kind == 1)].min(initial=999),
            ]
    if edges:
        return stamps
    return result.T


def main():
    d, s, teams, pair, u, z, age, actors, state = sample(details=True)
    shots, hp, kills, edge, victims, injury, death = labels(d, actors)
    counts = []
    for label, m in [
        ("all", age >= 0),
        ("recent", age < 999),
        ("quiet", age == 999),
        ("single", shots == 1),
        ("multiple", shots > 1),
    ]:
        counts.append(
            dict(
                group=label,
                n=m.sum(),
                fire=(shots[m] > 0).sum(),
                hit=(hp[m] > 0).sum(),
                amount=hp[m].sum(),
                over100=(hp[m] > 100).sum(),
                kill=(kills[m] > 0).sum(),
                multi=(kills[m] > 1).sum(),
                spread=(victims[m] > 1).sum(),
                near_end=edge[m].sum(),
            )
        )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotburst16_counts.csv", index=False)
    win = d.win.to_numpy(copy=True)
    opening = actors // 5 == d.k.to_numpy()[u] // 5

    def pool(x):
        return np.column_stack(
            [f(x[m].reshape(len(d), -1, x.shape[1]), axis=1) for m in [opening, ~opening] for f in [np.mean, np.max]]
        )

    direct = np.c_[state, pool(z[:, 4:])]
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        preds = {key: np.full(len(d), np.nan) for key in ["direct", "amount", "kill", "both", "forecast_only"]}
        aux = np.zeros((len(u), 3))
        outcomes = [hp > 0, hp.clip(max=100) / 100, kills > 0]
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks = [(tr & (s % 3 != h), tr & (s % 3 == h)) for h in range(3)] + [(tr, ~tr)]
            assert all(not np.isin(s[l], s[r]).any() for l, r in masks)
            inner = [(l[u], r[u]) for l, r in masks]
            p = np.column_stack([logistic(z[:, None, :], y[:, None], inner)[:, 0] for y in outcomes])
            aux[te[u]] = p[te[u]]
            designs = dict(
                direct=direct,
                amount=np.c_[direct, pool(p[:, :2])],
                kill=np.c_[direct, pool(p[:, 2:])],
                both=np.c_[direct, pool(p)],
                forecast_only=np.c_[np.ones(len(d)), pool(p)],
            )
            for key, x in designs.items():
                preds[key][te] = logistic(x[:, None, :], win[:, None], [(tr, ~tr), (tr, tr)])[te, 0]
        for j, key in enumerate(["hit", "hp_fraction", "kill"]):
            y = outcomes[j]
            pred = aux[:, j]
            top = np.argsort(-pred)[:100]
            good = top[y[top] > 0]
            timing = death if key == "kill" else injury
            rows.append(
                dict(
                    split=name,
                    task=key,
                    model="player",
                    mse=((pred - y) ** 2).mean(),
                    observed=y[top].mean(),
                    false_calls=100 - len(good),
                    coverage=len(good) / (y > 0).sum(),
                    median_ms=np.median(timing[good]) * 1000 / 64,
                    forecast=pred[top].mean(),
                )
            )
        for key, pred in preds.items():
            assert np.isfinite(pred).all()
            loss = (pred - win) ** 2
            for ref in ["direct", "amount"] if key == "both" else ["direct"]:
                delta = loss - (preds[ref] - win) ** 2
                boot = np.bincount(s, delta, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[draws].sum(
                    1
                )
                rows.append(
                    dict(
                        split=name,
                        task="win",
                        model=key,
                        ref=ref,
                        mse=loss.mean(),
                        delta=delta.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        logloss=-np.log(np.where(win, pred, 1 - pred)).mean(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotburst16_scores.csv", index=False)


if __name__ == "__main__":
    main()
