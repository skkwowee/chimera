"""Retrospective role contrast on fixed gapname16 strict attributable hits.
Own = maximum distance-weighted aim at any living enemy. Incoming is the
reverse, including obstructed geometry. Same-pair direction compares the
two actual participants directly. Scores are geometry proxies, not sight.
Top rank is among living teammates given true side. Candidate identity and
discharge timing define descriptive subsets only. Resample series jointly.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, load_forecasts


def main():
    h = development()[1]
    d = load_forecasts()[0]
    rows = []
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"gapname-{split}-local.npz")
        mask = z["target"]
        r = z["r"][mask]
        shot = np.load(OUT / "nextfire-local.npy")[r]
        gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        shot = np.where(shot > 0, shot, 193)
        gun = np.where(gun > 0, gun, 193)
        t = shot.min(1)
        hit = gun.min((1, 2))
        i, j = divmod(gun.reshape(len(r), -1).argmin(1), 10)
        assert ((t >= 32) & (t <= hit) & (hit <= 192) & (i == shot.argmin(1))).all()
        assert ((shot == t[:, None]).sum(1) == 1).all() and ((gun == hit[:, None, None]).sum((1, 2)) == 1).all()
        x = h[r, -1]
        live = x[:, :, 5] > 0
        side = np.arange(10) // 5
        pair = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
        n = np.arange(len(r))
        assert pair[n, i, j].all()
        series = d.series.to_numpy()[r]
        pred = z["forward"][mask]
        named = (pred[:, 0] == i) & (pred[:, 1] == j)
        for age in [0, 32]:
            p = h[r, -1 - age // 32]
            dist = np.linalg.norm(p[:, :, None, :3] - p[:, None, :, :3], axis=3)
            score = pair * np.exp(-degrees(p) / 15 - dist / 800)
            own = score.max(2)
            incoming = score.max(1)
            net = own - incoming
            directed = score[n, i, j] > score[n, j, i]
            stronger = net[n, i] > net[n, j]
            for scope, m in dict(
                all=t > 0, T=i < 5, CT=i >= 5, half_to_one=t < 64, one_plus=t >= 64, named=named, missed=~named
            ).items():
                group = pd.factorize(series[m])[0]
                size = np.bincount(group)
                w = np.random.default_rng(16).multinomial(len(size), np.ones(len(size)) / len(size), size=5000)
                for role, k in dict(shooter=i, victim=j).items():
                    team = live & (side == k[:, None] // 5)

                    def top(s, team=team, k=k, n=n):
                        return s[n, k] == np.where(team, s, -np.inf).max(1)

                    gap = net[n, k]
                    draws = (w @ np.bincount(group, weights=gap[m])) / (w @ size)
                    low, high = np.quantile(draws, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            age=age,
                            role=role,
                            cases=m.sum(),
                            series=len(size),
                            own=own[n, k][m].mean(),
                            incoming=incoming[n, k][m].mean(),
                            diff=gap[m].mean(),
                            low=low,
                            high=high,
                            own_higher=(gap[m] > 0).sum(),
                            own_top=top(own)[m].sum(),
                            incoming_top=top(incoming)[m].sum(),
                            expected=(1 / team.sum(1)[m]).sum(),
                            shooter_pair_stronger=directed[m].sum(),
                            shooter_net_stronger=stronger[m].sum(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapthreat.csv", index=False)
    print(out.query("scope=='all' or (age==0 and split=='maps')").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
