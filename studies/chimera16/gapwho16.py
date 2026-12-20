"""First discharge side wins among timely .30 multi_state warnings.
Unique shooter and damage dealer required. Identities observed afterward.
HP and manpower refer to the warning cutoff. Match each non-opponent case
to all opponent-first controls of same firing side and both live counts
with replacement, then add HP advantage bands below -50, -50..50, above 50.
No causal interpretation. The two splits overlap in development rounds.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, development, load_forecasts


def main():
    d = load_forecasts()[0]
    h = development()[1]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gapwarning-{split}-local.npz")
        r = z["r"]
        frame = d.iloc[r]
        rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        fire = np.load(OUT / "nextfire-local.npy")[r]
        gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        shot = np.where(fire > 0, fire, 193)
        hit = np.where(gun > 0, gun, 193).min(2)
        first = shot.min(1)
        damage = hit.min(1)
        valid = (first >= 32) & (first <= damage) & (damage <= 192)
        assert len(r) == 8854 and valid.sum() == 1091
        a, b = shot == first[:, None], hit == damage[:, None]
        unique = (a.sum(1) == 1) & (b.sum(1) == 1)
        same = (a & b).any(1)
        side = (a.argmax(1) // 5) == (b.argmax(1) // 5)
        ix = choose(rd, frame.seconds.to_numpy(), z["multi_state"] >= 0.30)
        good = ix[valid[ix]]
        strict = good[unique[good]]
        q = a.argmax(1) // 5
        win = frame.win.to_numpy() == (q == 0)
        hp = h[r, -1, :, 5].reshape(-1, 2, 5)

        def own(x, q=q):
            row = np.arange(len(x))
            return x[row, q], x[row, 1 - q]

        live, other = own((hp > 0).sum(2))
        health, opp = own(hp.sum(2))
        gap = health - opp
        groups = dict(
            same=strict[same[strict]],
            teammate=strict[side[strict] & ~same[strict]],
            opponent=strict[~side[strict]],
            same_side=strict[side[strict]],
        )
        ref = pd.read_csv(OUT / "gapidentity.csv").query("model=='multi_state' and threshold==.3").set_index("split")
        assert tuple(len(groups[key]) for key in ("same", "teammate", "opponent")) == tuple(
            ref.loc[split, ["same", "teammate", "opponent"]]
        )
        eq = (live == other) & (abs(gap) <= 50)
        for label, u in groups.items():
            c = groups["opponent"]
            matches = (q[u, None] == q[c]) & (live[u, None] == live[c]) & (other[u, None] == other[c])
            band = (gap > 50).astype(int) - (gap < -50).astype(int)
            for name, m in dict(alive=matches, health=matches & (band[u, None] == band[c])).items():
                select = m.any(1)
                x = u[select]
                control = (m[select] @ win[c].astype(float)) / m[select].sum(1)
                balanced = u[eq[u]]
                contrast = label != "opponent" and len(x) > 0
                rows.append(
                    dict(
                        split=split,
                        group=label,
                        control=name,
                        calls=len(ix),
                        timely=len(good),
                        ties=len(good) - len(strict),
                        n=len(u),
                        series=frame.series.iloc[u].nunique(),
                        wins=win[u].sum(),
                        rate=win[u].mean(),
                        t_fired=(q[u] == 0).sum(),
                        live=live[u].mean(),
                        enemy_live=other[u].mean(),
                        more=(live[u] > other[u]).sum(),
                        fewer=(live[u] < other[u]).sum(),
                        hp=health[u].mean(),
                        enemy_hp=opp[u].mean(),
                        hp_gap=gap[u].mean(),
                        balanced=len(balanced),
                        balanced_wins=win[balanced].sum(),
                        matched=len(x) if contrast else 0,
                        controls=m.any(0).sum() if contrast else 0,
                        matched_rate=win[x].mean() if contrast else np.nan,
                        opponent_rate=control.mean() if contrast else np.nan,
                        diff=(win[x] - control).mean() if contrast else np.nan,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapwho.csv", index=False)
    print(df.query("control=='health'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
