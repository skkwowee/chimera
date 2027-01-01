"""Retrospective spectator selection at opening kills. Involvement is not visibility."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekorder16 import OUT, choice, inputs


def run():
    d, lead, s, teams, pair, y, features, i, j = inputs()
    n = len(y)
    row = np.arange(n)
    opener = d.k.to_numpy()
    event = y < 40
    actor = np.where(event, i[row, y.clip(max=39)], -1)
    victim = np.where(event, j[row, y.clip(max=39)], -1)
    stay = (actor == opener) | (victim == opener)
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekorder16_scores.csv")
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        policies = {}
        for key in ["access", "current"]:
            prob = choice(features[key], y, np.ones(n), masks)
            loss = ((prob - np.eye(41)[y]) ** 2).sum(1).mean()
            ref = old.query("split==@split and task=='joint' and ref=='current'").iloc[0]
            np.testing.assert_allclose(loss, ref.brier if key == "access" else ref.baseline, atol=1e-7)
            joint = prob[:, :40]
            attack = np.zeros((n, 10))
            involved = np.zeros_like(attack)
            np.add.at(attack, (row[:, None], i), joint)
            np.add.at(involved, (row[:, None], j), joint)
            involved += attack
            np.testing.assert_allclose(involved.sum(1), 2 * joint.sum(1))
            for name, score in [("involve", involved), ("attack", attack)]:
                alt = score.copy()
                alt[row, opener] = -np.inf
                cam = alt.argmax(1)
                gain = score[row, cam] - score[row, opener]
                policies[key + "_" + name] = (cam, gain, involved[row, cam], involved[row, opener])
            if key == "access":
                top = i[row, joint.argmax(1)]
                policies["top_pair"] = (top, joint.max(1), involved[row, top], involved[row, opener])
        for budget in ["all", "tenth", "quarter"]:
            results = {}
            for name, (cam, gain, pick, hold) in policies.items():
                eligible = cam != opener
                switch = eligible.copy()
                if budget == "all":
                    if name != "top_pair":
                        switch &= gain > 0
                else:
                    switch[:] = False
                    for _, test in masks:
                        count = round(test.sum() * (0.1 if budget == "tenth" else 0.25))
                        ids = np.flatnonzero(test & eligible)
                        assert len(ids) >= count
                        switch[ids[np.argsort(-gain[ids], kind="stable")[:count]]] = True
                selected = np.where(switch, cam, opener)
                assert (selected != d.v.to_numpy()).all()
                hit = (selected == actor) | (selected == victim)
                usable = hit & (~switch | (lead >= 16))
                results[name] = (switch, hit, usable, np.where(switch, pick, hold), selected)
            for name, (switch, hit, usable, expected, selected) in results.items():
                for baseline in ["stay", "access_attack", "top_pair", "current_involve"]:
                    if name != "access_involve" and baseline != "stay":
                        continue
                    other = stay if baseline == "stay" else results[baseline][2]
                    if budget != "all" and baseline != "stay":
                        assert switch.sum() == results[baseline][0].sum()
                    delta = usable.astype(float) - other
                    boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            budget=budget,
                            policy=name,
                            baseline=baseline,
                            n=n,
                            events=event.sum(),
                            switches=switch.sum(),
                            false_switches=sum(switch & ~hit),
                            late=sum(hit & ~usable),
                            hits=hit.sum(),
                            expected=expected.sum(),
                            attacker=sum(selected == actor),
                            lead64=sum(hit & (lead >= 64)),
                            usable=usable.sum(),
                            reference=other.sum(),
                            delta=delta.mean(),
                            low=lo,
                            high=hi,
                        )
                    )
    df = pd.DataFrame(rows)
    print(df.query("split=='series' and (policy=='access_involve' or budget=='all')").to_string(index=False))
    df.to_csv(OUT / "worldrelaypeekcamera16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
