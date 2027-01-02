"""Test current view alignment and distinguish previously involved players."""

import numpy as np
import pandas as pd
from worldrelayopentraderswitch16 import OUT, choice, collapse, degrees, sample


def main():
    d, label, lag, history, u, w, z, live, current, _ = sample()
    row = np.arange(len(d))
    r = row[:, None]
    outcome = label.any(1)
    truth = np.c_[collapse(label), ~outcome]

    def both(a):
        return np.dstack([a, np.roll(a, 20, axis=1)])

    sent = history.max(2)
    taken = history.max(1)
    seen = (history[r, u, w] + history[r, w, u]) > 0
    base = np.dstack([z, seen, both(np.dstack([~live[r, u], sent[r, u], taken[r, u]]))])
    valid = live[r, u] & live[r, w]
    dist = np.linalg.norm(current[r, u, :3] - current[r, w, :3], axis=2)

    def aim(x):
        return np.exp(-degrees(x)[r, u, w] / 12)

    now = aim(current)

    involved = (sent + taken) > 0
    shared = (involved[r, u] | involved[r, w]) & label
    switch = (sent[r, u] > 0) & label
    groups = dict(all=outcome, shared=shared.any(1), separate=outcome & ~shared.any(1), same_shooter=switch.any(1))
    print({k: v.sum() for k, v in groups.items()})
    swapped = current.copy()
    for i in row:
        for side in (0, 1):
            ids = np.flatnonzero(live[i] & (np.arange(10) // 5 == side))
            swapped[i, ids, 3:5] = current[i, np.roll(ids, 1), 3:5]
    distance = np.dstack([base, valid * np.exp(-dist / 900)])
    models = dict(
        distance=distance,
        swap=np.dstack([distance, both(aim(swapped) * valid)]),
        aligned=np.dstack([distance, both(now * valid)]),
    )
    draws = np.random.default_rng(16)
    out = []
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()

    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        boots = draws.integers(s.max() + 1, size=(3000, s.max() + 1))

        for model, x in models.items():
            p = choice(x, label, masks)[:, :40]
            pairs = collapse(p)
            risk = pairs.sum(1)
            loss = -np.log(np.c_[pairs, 1 - risk][truth])
            if model == "distance":
                ref = loss
            boot = np.bincount(s, loss - ref)[boots].sum(1) / np.bincount(s)[boots].sum(1)
            top = np.argsort(-pairs.max(1))[:100]
            match = collapse(label)[row, pairs.argmax(1)]
            direction = label[row, p.argmax(1)]
            for role, idx in groups.items():
                out.append(
                    dict(
                        split=name,
                        model=model,
                        role=role,
                        n=idx.sum(),
                        loss=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        brier=((risk - outcome) ** 2).mean(),
                        expected_pairs=pairs.max(1)[top].sum(),
                        in_top=idx[top].sum(),
                        correct_top=(idx & match)[top].sum(),
                        correct=(idx & match).sum(),
                        directed=(idx & direction).sum(),
                        identity=-np.log((pairs[idx] / risk[idx, None])[collapse(label)[idx]]).mean(),
                    )
                )
    frame = pd.DataFrame(out)
    print(frame[(frame.split == "series") | (frame.role == "all")].round(5).to_string(index=False))
    frame.to_csv(OUT / "worldrelayopentraderroles16_scores.csv", index=False)


if __name__ == "__main__":
    main()
