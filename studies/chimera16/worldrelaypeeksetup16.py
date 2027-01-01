"""Score post-opening cuts with a delay penalty only when moving cameras."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekcost16 import fit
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
    z = features["access"]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekcamera16_scores.csv")
    rows = []

    def involve(prob):
        score = np.zeros((n, 10))
        for slot in [i, j]:
            np.add.at(score, (row[:, None], slot), prob)
        np.testing.assert_allclose(score.sum(1), 2 * prob.sum(1))
        return score

    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        prob = choice(z, y, np.ones(n), masks)[:, :40]
        raw = involve(prob)
        hold = raw[row, opener]
        for delay in [16, 32]:
            ready = event & (lead >= delay)
            fraction = np.zeros(n)
            for tr, te in masks:
                fraction[te] = ready[tr & event].mean()
            _, beta = fit(z[row, y], ready, None, s, masks=[(tr & event, te) for tr, te in masks], coefficients=True)
            conditional = 1 / (1 + np.exp(-np.einsum("npc,nc->np", z[:, :40], beta)))
            direct = choice(z, np.where(ready, y, 40), np.ones(n), masks)[:, :40]
            policies = dict(
                raw=raw,
                constant=raw * fraction[:, None],
                conditional=involve(prob * conditional),
                direct=involve(direct),
            )
            for budget in ["positive", "tenth", "quarter"]:
                results = {}
                for name, score in policies.items():
                    alt = score.copy()
                    alt[row, opener] = -np.inf
                    cam = alt.argmax(1)
                    gain = alt[row, cam] - hold
                    switch = gain > 0
                    if budget != "positive":
                        switch[:] = False
                        for _, te in masks:
                            ids = np.flatnonzero(te)
                            count = round(len(ids) * (0.1 if budget == "tenth" else 0.25))
                            switch[ids[np.argsort(-gain[ids], kind="stable")[:count]]] = True
                    assert (cam != opener).all() and (cam != d.v.to_numpy()).all()
                    hit = (cam == actor) | (cam == victim)
                    usable = np.where(switch, hit & ready, stay)
                    results[name] = (switch, hit, usable, np.where(switch, alt[row, cam], hold))
                if delay == 16:
                    prior = old.query("split==@split and policy=='access_involve' and baseline=='stay'")
                    record = prior[prior.budget == ("all" if budget == "positive" else budget)].iloc[0]
                    assert results["raw"][2].sum() == record.usable and results["raw"][0].sum() == record.switches
                for name, (switch, hit, usable, score) in results.items():
                    delta = usable.astype(float) - results["raw"][2]
                    boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            ticks=delay,
                            budget=budget,
                            model=name,
                            n=n,
                            ready=ready.sum(),
                            cuts=switch.sum(),
                            miss=sum(switch & ~hit),
                            late=sum(switch & hit & ~ready),
                            timely=sum(switch & hit & ready),
                            added=sum(usable & ~stay),
                            lost=sum(stay & ~usable),
                            total=usable.sum(),
                            expected=score.sum(),
                            gain_vs_raw=delta.sum(),
                            low=lo,
                            high=hi,
                        )
                    )
    df = pd.DataFrame(rows)
    print(df.query("split=='series'").to_string(index=False))
    df.to_csv(OUT / "worldrelaypeeksetup16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
