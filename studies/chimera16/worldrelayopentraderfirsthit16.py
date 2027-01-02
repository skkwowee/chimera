"""First opposing firearm damage at ticks 33 to 64 and winner resource controls."""

import numpy as np
import pandas as pd
from worldrelayopentraderexposure16 import OUT, logistic, sight


def sample():
    d, side, base, arms, x, k, _, _, u, v, r, line, clear, aim = sight()
    n = len(d)
    now = np.c_[base, arms["motion"] * (2 * side.astype(float) - 1)[:, None]]

    def pool(score):
        return score[:, :20].max(1) - score[:, 20:].max(1)

    def counts(m):
        return np.c_[m[:, :20].sum(1), m[:, 20:].sum(1)]

    geometry = np.c_[now, counts(line[:, :, -1]), counts(clear)]
    score = aim * clear

    opener = (u == k[:, None]) | (v == k[:, None])
    other = ~opener
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    first = np.zeros_like(clear)
    lag = np.zeros(n, int)
    ties = 0
    for j, (key, t) in enumerate(zip(d.kill_row, d.kill_tick)):
        lo, hi = np.searchsorted(events[:, 0], [key, key + 1])
        _, tick, src, dst, gun, kind, hp = events[lo:hi].T
        ok = (
            (tick > t + 32)
            & (tick <= t + 64)
            & (kind == 0)
            & (gun == 1)
            & (hp > 0)
            & (src >= 0)
            & (dst >= 0)
            & (src // 5 != dst // 5)
        )
        if not ok.any():
            continue
        stamp = tick[ok].min()
        at = ok & (tick == stamp)
        ids = np.unique(src[at] * 10 + dst[at])
        if len(ids) > 1:
            ties += 1
            continue
        first[j] = u[j] * 10 + v[j] == ids.item()
        assert first[j].sum() == 1
        lag[j] = stamp - t - 32
    print("unique,other,ties", first.sum(), (first & other).sum(), ties)
    hp = x[r, u, 5] / 100
    equip = x[r, u, 7] / 5000
    ready = (x[r, u, 9] == 0) & (x[r, u, 8] > 0)
    dist = np.linalg.norm(x[r, u, :3] - x[r, v, :3], axis=2)
    resources = np.stack(
        [
            np.ones_like(aim),
            opener,
            clear,
            np.exp(-dist / 900),
            hp,
            equip,
            ready,
            x[r, v, 5] / 100,
            x[r, v, 7] / 5000,
            np.roll(clear, 20, axis=1),
        ],
        axis=2,
    )
    edge = dict(resources=resources, aligned=np.dstack([resources, score, np.roll(score, 20, axis=1)]))
    mask = clear & other
    controls = np.c_[
        geometry,
        counts(mask),
        pool(mask * hp),
        pool(mask * equip),
        pool(mask * ready.astype(float)),
        pool(mask * x[r, v, 5] / 100),
    ]
    bank = dict(
        resources=controls, aligned=np.c_[controls, pool(mask * aim)], opener=np.c_[controls, pool(opener * score)]
    )
    y = d.win.to_numpy() == side
    return d, y, bank, edge, first, other, lag, aim


def main():
    d, y, bank, edge, first, other, lag, _ = sample()
    n = len(d)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        for task, models, target in [("winner", bank, y[:, None]), ("first", edge, first)]:
            losses = {}
            for model, features in models.items():
                z = features if task == "first" else features[:, None, :]
                pred = logistic(z, target, masks)
                use = other if task == "first" else np.ones_like(target)
                loss = (((pred - target) ** 2) * use).sum(1) / use.sum(1)
                losses[model] = loss
                diff = loss - losses["resources"]
                boot = np.bincount(s, diff)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                entry = dict(
                    split=name,
                    task=task,
                    model=model,
                    brier=loss.mean(),
                    lo=np.quantile(boot, 0.025),
                    hi=np.quantile(boot, 0.975),
                )
                if task == "first":
                    # One best non-opener pair per opening. All other events count as misses.
                    pair_score = pred * other
                    idx = pair_score.argmax(1)
                    top = np.argsort(-pair_score.max(1))[:100]
                    good = first[np.arange(n), idx]
                    matched = top[good[top]]
                    obs = first & other
                    entry.update(
                        named=good.sum(),
                        top100=len(matched),
                        forecast=pair_score.max(1)[top].mean(),
                        coverage=len(matched) / obs.sum(),
                        median_ms=np.median(lag[matched]) * 1000 / 64,
                        conditional_bits=-np.log2((pair_score / pair_score.sum(1, keepdims=True))[obs]).mean(),
                    )
                rows.append(entry)
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderfirsthit16_scores.csv", index=False)


if __name__ == "__main__":
    main()
