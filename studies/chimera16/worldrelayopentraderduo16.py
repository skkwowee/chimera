"""Forecast unordered first-contact identity and evaluate errors at matched alert budgets."""

import numpy as np
import pandas as pd
from worldrelayopentraderlead16 import OUT, choice, design


def collapse(mat):
    return mat[:, :20] + mat[:, 20:40]


def main():
    d, first, lag, candidates = design()
    early = first & (lag[:, None] < 16)
    target = first & (lag[:, None] >= 16)
    timely = collapse(target)
    truth = np.c_[timely, ~timely.any(1)]
    assert (truth.sum(1) == 1).all()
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
            if key == "reverse":
                continue
            any_time = choice(z, first, masks)

            h = choice(z, early, masks)
            conditional = choice(z, target, [(tr & ~early.any(1), te) for tr, te in masks])
            directed = conditional[:, :40] * h[:, 40, None]
            joint = collapse(directed)
            mass = joint.sum(1)
            matrix = joint.reshape(-1, 4, 5)
            marginal = (matrix.sum(2)[:, :, None] * matrix.sum(1)[:, None, :] / mass[:, None, None]).reshape(-1, 20)
            np.testing.assert_allclose(marginal.sum(1), mass)
            ref = -np.log(np.c_[marginal, 1 - mass][truth])
            for model, p in dict(product=marginal, unordered=joint, anytime=collapse(any_time)).items():
                idx = p.argmax(1)
                top = np.argsort(-p.max(1))[:100]
                hits = top[timely[top, idx[top]]]
                late = top[early[top].any(1)]
                wrong = timely[top].any(1).sum() - len(hits)
                absent = (~first[top].any(1)).sum()
                assert len(hits) + len(late) + wrong + absent == 100
                entry = dict(
                    split=name,
                    design=key,
                    model=model,
                    correct=len(hits),
                    late=len(late),
                    late_same=collapse(early)[late, idx[late]].sum(),
                    absent=absent,
                    wrong=wrong,
                    coverage=len(hits) / timely.sum(),
                    median_ms=np.median(lag[hits]) * 1000 / 64,
                )
                if model != "anytime":
                    loss = -np.log(np.c_[p, 1 - mass][truth])
                    boot = np.bincount(s, loss - ref)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                    entry.update(
                        logloss=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        forecast=p.max(1)[top].mean(),
                        pair_bits=-np.log2((p / mass[:, None])[timely]).mean(),
                    )
                if model == "unordered":
                    entry.update(
                        directed_same_budget=target[top, directed.argmax(1)[top]].sum(),
                        timely_named=timely[np.arange(len(d)), idx].sum(),
                    )
                rows.append(entry)
    table = pd.DataFrame(rows)
    print(table[(table.split == "series") | (table.design == "forward")].round(5).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderduo16_scores.csv", index=False)


if __name__ == "__main__":
    main()
