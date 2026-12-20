"""Development replay control for supportline's teammate-injury alerts.

One alert per player-round. Compare a clear static ray to the nearest
injured teammate vs all four rays blocked, without replacement across
rounds. Match exact map, side, phase and subset, plus calipers below.
Static geometry ignores attention, smoke and dynamic obstacles. Shared
means each player exchanges HP damage in either direction with a common
opponent within five seconds. Future outcomes are labels only. Intervals
resample series, conditional on fixed matches. No causal interpretation.
"""

import numpy as np
import pandas as pd
from coachbackup16 import signals
from history16 import OUT, development, load_forecasts
from supportline16 import barriers


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, rules = signals(h)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    f = pd.DataFrame(dict(rd=rd[r], slot=i, time=d.seconds.to_numpy()[r]))
    ix = f[rules["injury"]].sort_values("time").drop_duplicates(["rd", "slot"]).index.to_numpy()
    r, i, j = r[ix], i[ix], j[ix]
    blocked, detour = barriers(r, i, j)
    x = h[r, -1]
    a = np.arange(len(r))

    def movement(slot):
        return np.linalg.norm(x[a, slot, :2] - h[r, -3, slot, :2], axis=1)

    z = pd.DataFrame(
        dict(
            series=d.series.to_numpy()[r],
            split=np.where(r < n, "scored", "extra"),
            rd=rd[r],
            side=i // 5,
            phase=x[a, i, 13] > 0,
            map=d["map"].to_numpy()[r],
            seconds=d.seconds.to_numpy()[r],
            gap=np.linalg.norm(x[a, i, :3] - x[a, j, :3], axis=1),
            hp=x[a, i, 5],
            ally_hp=x[a, j, 5],
            move=movement(i),
            ally_move=movement(j),
            height=abs(x[a, i, 2] - x[a, j, 2]),
            detour=detour,
        )
    )
    cols = ["gap", "seconds", "hp", "ally_hp", "move", "ally_move"]
    l, q = np.where((~blocked[:, None]) & blocked[None, :])
    valid = rd[r[l]] != rd[r[q]]
    for key in ["split", "map", "side", "phase"]:
        valid &= z[key].to_numpy()[l] == z[key].to_numpy()[q]
    l, q = l[valid], q[valid]
    matches = {}
    for mode, scale in [
        ("broad", [200, 35, 50, 50, 110, 110]),
        ("distance", [50, 35, 50, 50, 110, 110]),
        ("tight", [125, 25, 35, 35, 80, 80]),
        ("terrain", [200, 35, 50, 50, 110, 110]),
    ]:
        values = z[cols].to_numpy() / scale
        cost = abs(values[l] - values[q])
        use = cost.max(1) <= 1
        if mode == "terrain":
            use &= (detour[l] == detour[q]) & (abs(z.height.to_numpy()[l] - z.height.to_numpy()[q]) <= 80)
        used = set()
        pairs = []
        for k in np.argsort((cost**2).sum(1)):
            if use[k] and l[k] not in used and q[k] not in used:
                pairs.append((l[k], q[k]))
                used.update((l[k], q[k]))
        matches[mode] = np.asarray(pairs)
    # Outcome-only measurements. Include windows with neither player engaging.
    damage = np.load(OUT / "outcomes-local.npz")["damage"]
    times = np.where(damage > 0, damage, 999)
    own = np.minimum(times[r, i], times[r, :, i])
    other = np.minimum(times[r, j], times[r, :, j])
    onset = np.where(other <= 320, own, 999).min(1)
    shared = onset <= 320
    assert shared[r < n].sum() == 115 and shared[r >= n].sum() == 154
    both = ((damage[r, i] > 0) & (damage[r, j] > 0)).any(1)
    rows = []
    rng = np.random.default_rng(16)
    for mode, p in matches.items():
        for split in ["pooled", "scored", "extra"]:
            pair = p if split == "pooled" else p[z.split.to_numpy()[p[:, 0]] == split]
            groups, ids = np.unique(z.series.to_numpy()[pair], return_inverse=True)
            ids = ids.reshape(pair.shape)
            size = len(groups)
            draws = rng.multinomial(size, np.ones(size) / size, size=4000)
            rates = []
            for arm, g in enumerate(pair.T):
                numer = draws @ np.bincount(ids[:, arm], weights=shared[g], minlength=size)
                denom = draws @ np.bincount(ids[:, arm], minlength=size)
                rates.append(numer / np.where(denom, denom, np.nan))
            lower, upper = np.nanquantile(rates[0] - rates[1], [0.025, 0.975])
            diff = shared[pair[:, 0]].mean() - shared[pair[:, 1]].mean()
            for key, g in zip(["clear", "blocked"], pair.T, strict=True):
                rows.append(
                    dict(
                        mode=mode,
                        split=split,
                        arm=key,
                        pairs=len(g),
                        series=size,
                        shared=shared[g].sum(),
                        rate=shared[g].mean(),
                        both_deal=both[g].sum(),
                        lead_2s=(shared[g] & (onset[g] >= 128)).sum(),
                        gap_rate=diff,
                        lower=lower,
                        upper=upper,
                        **z.iloc[g][cols + ["height", "detour"]].mean().to_dict(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "supportmatch.csv", index=False, float_format="%.6f")
    print(out.iloc[:, :13].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
