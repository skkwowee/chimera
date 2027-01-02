"""Forecast first opposing firearm damage 1–3 seconds after opening death."""

import numpy as np
import pandas as pd
from worldrelayopentraderactor16 import participants
from worldrelayopentraderclock16 import OUT, choice, collapse, data


def main():
    d, z, _, _, t, u, w = data(0, details=True)
    n = len(d)
    row = np.arange(n)
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    label = np.zeros_like(u, bool)
    early = np.zeros_like(u, float)
    lag = np.zeros(n, int)
    for j, (key, tick) in enumerate(zip(d.kill_row, t)):
        lo, hi = np.searchsorted(e[:, 0], [key, key + 1])
        _, stamp, src, dst, gun, kind, hp = e[lo:hi].T
        ok = (
            (stamp > tick)
            & (stamp <= tick + 192)
            & (gun == 1)
            & (kind == 0)
            & (hp > 0)
            & (src >= 0)
            & (dst >= 0)
            & (src // 5 != dst // 5)
        )
        if not ok.any():
            continue
        when = stamp[ok].min()
        lag[j] = when - tick
        at = ok & (stamp == when)
        ids = np.unique(src[at] * 10 + dst[at])
        if lag[j] <= 64:
            m = np.isin(10 * u[j] + w[j], ids)
            assert m.any()
            early[j] = m / m.sum()
        elif len(ids) == 1:
            label[j] = u[j] * 10 + w[j] == ids.item()
            assert label[j].sum() == 1
    actual = participants(collapse(label)) > 0

    gap = early.any(1)
    outcome = label.any(1)
    truth = np.c_[collapse(label), ~outcome]
    print(
        "openings, early, timely, ties after 1s, no hit",
        n,
        gap.sum(),
        outcome.sum(),
        ((lag > 64) & ~outcome).sum(),
        (lag == 0).sum(),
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

        sample = draws.integers(s.max() + 1, size=(3000, s.max() + 1))

        direct = choice(z, label, masks)[:, :40]
        survival = choice(z, early, masks)[:, 40]
        conditional = choice(z, label, [(tr & ~gap, te) for tr, te in masks])[:, :40]
        for model, p in dict(direct=direct, staged=survival[:, None] * conditional).items():
            pairs = collapse(p)
            players = participants(pairs)
            risk = pairs.sum(1)
            loss = -np.log(np.c_[pairs, 1 - risk][truth])
            brier = (risk - outcome) ** 2
            if model == "direct":
                ref = loss
            boot = np.bincount(s, loss - ref)[sample].sum(1) / np.bincount(s)[sample].sum(1)
            for policy, score in dict(pressure=risk, participant=players.max(1), duel=pairs.max(1)).items():
                top = np.argsort(-score)[:100]
                hit = actual[row, players.argmax(1)]
                match = collapse(label)[row, pairs.argmax(1)]
                good = top[hit[top]]
                out.append(
                    dict(
                        split=name,
                        model=model,
                        policy=policy,
                        loss=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        event_brier=brier.mean(),
                        expected=risk[top].sum(),
                        events=outcome[top].sum(),
                        early=gap[top].sum(),
                        ties=((lag[top] > 64) & ~outcome[top]).sum(),
                        absent=(lag[top] == 0).sum(),
                        players=len(good),
                        pairs=match[top].sum(),
                        median_ms=np.median(lag[good]) * 1000 / 64,
                        coverage=len(good) / outcome.sum(),
                    )
                )
    table = pd.DataFrame(out)
    print(table.round(5).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderlong16_scores.csv", index=False)


if __name__ == "__main__":
    main()
