"""Forecast the next unique damage pair with all earlier damage competing."""

import numpy as np
import pandas as pd
from worldrelayopentraderclock16 import OUT, choice, collapse, data


def contact():
    d, z, first, lag, t, u, w = data(16, details=True)
    target = collapse(first)
    n = len(d)
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    hit = np.zeros_like(target)
    active = np.zeros_like(target)
    gap = np.zeros(n, bool)
    early = np.zeros_like(first, dtype=float)
    for j, (key, stamp) in enumerate(zip(d.kill_row, t)):
        a, b = np.searchsorted(e[:, 0], [key, key + 1])
        _, tick, src, dst, gun, kind, hp = e[a:b].T
        past = (tick > stamp - 48) & (tick <= stamp + 16) & (gun == 1)
        damage = (kind == 0) & (hp > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)
        gap[j] = (damage & (tick > stamp + 16) & (tick <= stamp + 32)).any()
        if gap[j]:
            start = tick[damage & (tick > stamp + 16)].min()
            m = damage & (tick == start)
            pairs = np.isin(10 * u[j] + w[j], 10 * src[m] + dst[m])
            assert pairs.any()
            early[j] = pairs / pairs.sum()
        prior = past & damage
        hit[j] = collapse(np.isin(10 * u[j] + w[j], 10 * src[prior] + dst[prior])[None])[0]
        ids = np.r_[src[past & (kind == 2)], dst[prior]]
        active[j] = collapse(np.isin(u[j], ids)[None])[0] | hit[j]
    timely = first & ~gap[:, None]
    target = collapse(timely)
    truth = np.c_[target, ~target.any(1)]
    np.testing.assert_allclose(early.sum(1), gap)
    print(
        "early, tied early, timely, quiet timely",
        gap.sum(),
        ((early > 0).sum(1) > 1).sum(),
        target.sum(),
        (target & ~active).sum(),
    )
    context = np.dstack([z, np.tile(active, (1, 2)), np.tile(hit, (1, 2))])
    return d, z, first, lag, target, truth, gap, early, timely, active, context


def main():
    d, z, first, lag, target, truth, gap, early, timely, active, context = contact()
    row = np.arange(len(d))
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

        sample = draws.integers(s.max() + 1, size=(3000, s.max() + 1))
        for design, features in dict(base=z, context=context).items():
            rank = collapse(choice(features, first, masks))
            direct = collapse(choice(features, timely, masks))
            survive = choice(features, early, masks)[:, 40]
            conditional = collapse(choice(features, timely, [(tr & ~gap, te) for tr, te in masks]))
            for model, p in dict(direct=direct, staged=survive[:, None] * conditional, window=rank).items():
                full = np.c_[p, 1 - p.sum(1)]
                assert (full > 0).all()
                loss = -np.log(full[truth])
                if model == "direct" and design == "base":
                    ref = loss
                boot = np.bincount(s, loss - ref)[sample].sum(1) / np.bincount(s)[sample].sum(1)
                for scope, scores in dict(all=p, quiet=p * ~active).items():
                    best = scores.argmax(1)
                    top = np.argsort(-scores.max(1))[:100]
                    assert (scores.max(1)[top] > 0).all()
                    good = target[row, best]
                    hits = top[good[top]]
                    late = gap[top].sum()
                    wrong = target[top].sum() - len(hits)
                    missing = (~gap[top] & ~first[top].any(1)).sum()
                    assert late + wrong + missing + len(hits) == 100
                    entry = dict(
                        split=name,
                        design=design,
                        model=model,
                        scope=scope,
                        correct=len(hits),
                        early=late,
                        wrong=wrong,
                        no_unique=missing,
                        quiet_correct=(~active[hits, best[hits]]).sum(),
                        median_ms=np.median(lag[hits]) * 1000 / 64,
                        coverage=len(hits) / target.sum(),
                    )
                    if model != "window":
                        entry.update(expected=scores.max(1)[top].sum())
                        if scope == "all":
                            entry.update(logloss=loss.mean(), lo=np.quantile(boot, 0.025), hi=np.quantile(boot, 0.975))
                    out.append(entry)
    table = pd.DataFrame(out)
    print(
        table[(table.split == "series") | ((table.model == "staged") & (table.scope == "all"))]
        .round(5)
        .to_string(index=False)
    )
    table.to_csv(OUT / "worldrelayopentradercontact16_scores.csv", index=False)


if __name__ == "__main__":
    main()
