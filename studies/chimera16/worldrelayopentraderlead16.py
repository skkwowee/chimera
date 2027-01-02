"""One early-warning forecast per opening, including immediate hits as competing outcomes."""

import numpy as np
import pandas as pd
from worldrelayopentradercorner16 import project as moving
from worldrelayopentraderlateral16 import OUT, choice, project, visibility


def design():
    d, edge, first, lag, aim, unique, truth, x, _, _, u, v, _, _, flash, veil, blocked, prior, groups = visibility()
    ok, opened, speed = project(d, x, u, v, blocked)

    rays = moving(d, x, u, v, blocked)
    flags = np.stack([flash, veil, blocked, prior], axis=2)
    probe = opened.any(2)
    fixed = np.dstack([edge["aligned"], flags, np.roll(flags, 20, axis=1), aim, np.roll(aim, 20, axis=1)])

    def both(z):
        return np.dstack([z, np.roll(z, 20, axis=1)])

    fixed = np.dstack([fixed, both(np.dstack([ok.mean(2), abs(speed), probe, probe * aim[:, :, None]]))])

    def add(z):
        return np.dstack([fixed, both(np.dstack([z, z * aim[:, :, None]]))])

    return (
        d,
        first,
        lag,
        dict(fixed=fixed, forward=add(rays[:, :, 0]), reverse=add(rays[:, :, 1]), either=add(rays.any(2))),
    )


def main():
    d, first, lag, candidates = design()
    early = first & (lag[:, None] < 16)
    target = first & (lag[:, None] >= 16)
    truth = np.c_[target, ~target.any(1)]
    print("immediate, timely", early.sum(), target.sum())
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

        for key, z in candidates.items():
            any_time = choice(z, first, masks)
            direct = choice(z, target, masks)
            h = choice(z, early, masks)
            conditional = choice(z, target, [(tr & ~early.any(1), te) for tr, te in masks])
            stage = conditional[:, :40] * h[:, 40, None]
            staged = np.c_[stage, 1 - stage.sum(1)]
            for model, p in dict(direct=direct, staged=staged, anytime=any_time).items():
                np.testing.assert_allclose(p.sum(1), 1)
                loss = -np.log(p[truth])
                if key == "fixed" and model == "direct":
                    ref = loss
                boot = np.bincount(s, loss - ref)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                pair = p[:, :40].argmax(1)
                top = np.argsort(-p[:, :40].max(1))[:100]
                hits = top[target[top, pair[top]]]
                late = early[top].any(1).sum()
                absent = (~first[top].any(1)).sum()
                wrong = target[top].any(1).sum() - len(hits)
                assert len(hits) + late + absent + wrong == 100
                entry = dict(
                    split=name,
                    design=key,
                    model=model,
                    correct=len(hits),
                    late=late,
                    no_unique=absent,
                    wrong=wrong,
                    coverage=len(hits) / target.sum(),
                    median_ms=np.median(lag[hits]) * 1000 / 64,
                )
                if model != "anytime":
                    entry.update(
                        forecast=p[top, :40].max(1).mean(),
                        logloss=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                    )
                rows.append(entry)
    table = pd.DataFrame(rows)
    print(table[(table.split == "series") | (table.design == "forward")].round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderlead16_scores.csv", index=False)


if __name__ == "__main__":
    main()
