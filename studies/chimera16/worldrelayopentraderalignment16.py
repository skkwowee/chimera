"""Hold sightline counts fixed when adding aim alignment at +32 ticks."""

import numpy as np
import pandas as pd
from worldrelayopentraderexposure16 import OUT, logistic, sight


def main():
    d, side, base, arms, x, k, _, _, u, v, r, line, clear, aim = sight()
    n = len(d)
    now = np.c_[base, arms["motion"] * (2 * side.astype(float) - 1)[:, None]]

    def pool(score):
        return score[:, :20].max(1) - score[:, 20:].max(1)

    def counts(m):
        return np.c_[m[:, :20].sum(1), m[:, 20:].sum(1)]

    geometry = np.c_[now, counts(line[:, :, -1]), counts(clear)]
    score = aim * clear
    both = clear & np.roll(clear, 20, axis=1)
    row = np.arange(n)
    peak = score.argmax(1)
    attacker = u[row, peak]
    target = v[row, peak]

    def without(slot):
        return score * (u != slot[:, None]) * (v != slot[:, None])

    print(
        "any clear, mutual, multiple unordered",
        clear.any(1).sum(),
        both.any(1).sum(),
        ((clear[:, :20] | clear[:, 20:]).sum(1) > 1).sum(),
    )
    print("peak involves opener", ((clear.any(1)) & ((attacker == k) | (target == k))).sum())
    candidates = (
        (x[:, :, 5] > 0) & ((np.arange(10) // 5) == (attacker[:, None] // 5)) & (np.arange(10) != attacker[:, None])
    )
    other = np.where(candidates, np.random.default_rng(16).random(candidates.shape), -1).argmax(1)
    assert candidates[row, other].all()
    bank = dict(
        geometry=geometry,
        no_teammate=np.c_[geometry, pool(without(other))],
        opener_only=np.c_[geometry, pool(score * ((u == k[:, None]) | (v == k[:, None])))],
        aim_only=np.c_[geometry, pool(aim)],
        aligned=np.c_[geometry, pool(score)],
        mutual=np.c_[geometry, pool(score * both)],
        no_opener=np.c_[geometry, pool(without(k))],
        no_peak_target=np.c_[geometry, pool(without(target))],
        no_peak_shooter=np.c_[geometry, pool(without(attacker))],
    )
    y = d.win.to_numpy() == side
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

        losses = {}
        for model, z in bank.items():
            p = logistic(z[:, None, :], y[:, None], masks)[:, 0]
            loss = (p - y) ** 2
            losses[model] = loss
        for model, loss in losses.items():
            for ref in ["geometry", "aligned"] if model not in ("geometry", "aligned") else ["geometry"]:
                diff = loss - losses[ref]
                boot = np.bincount(s, diff)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                rows.append(
                    dict(
                        split=name,
                        model=model,
                        ref=ref,
                        brier=loss.mean(),
                        delta=diff.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                    )
                )
    table = pd.DataFrame(rows)
    print(table[(table.ref == "geometry") | (table.split == "series")].round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderalignment16_scores.csv", index=False)


if __name__ == "__main__":
    main()
