"""Round-end selection in two development samples, measured from the injury.
Historical first firearm injury per victim aged 33..96 excludes tied hurt rows.
Forward first within 128 ticks requires one shooter; same-shooter multi-hit
ticks can remain. Hidden is defined at forecast per delayrisk16, preplant only.
Forward lethality uses a death on that tick, not necessarily from that bullet.
Return is firearm damage by another teammate to the shooter in ticks +1..32.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    stop = round_limits(d)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []

    def summarize(sample, r, j, remaining, lethal, reply):
        assert (remaining >= 0).all() and (remaining[reply > 0] >= reply[reply > 0]).all()
        win = d.win.to_numpy()[r] == (j < 5)
        for split, g in dict(scored=r < n, extra=r >= n).items():
            for phase, b in dict(
                all=g,
                under32=remaining < 32,
                at_least32=remaining >= 32,
                under96=remaining < 96,
                at_least96=remaining >= 96,
            ).items():
                for status, m in dict(all=g, lethal=lethal, nonlethal=~lethal).items():
                    a = g & b & m
                    if not a.any():
                        continue
                    rows.append(
                        dict(
                            split=split,
                            sample=sample,
                            phase=phase,
                            status=status,
                            injuries=a.sum(),
                            rounds=np.unique(rd[r[a]]).size,
                            lethal_count=lethal[a].sum(),
                            lethal_rate=lethal[a].mean(),
                            same_tick_end=(remaining[a] == 0).sum(),
                            under32=(remaining[a] < 32).sum(),
                            under96=(remaining[a] < 96).sum(),
                            under320=(remaining[a] < 320).sum(),
                            median_remaining_s=np.median(remaining[a]) / 64,
                            helped=(reply[a] > 0).sum(),
                            rate=(reply[a] > 0).mean(),
                            victim_side_win=win[a].mean(),
                        )
                    )

    history = np.load(OUT / "retaliate-local.npz")
    event = history["event"]
    r, j = np.where((event[..., 0] > 0) & (event[..., 5] == 0))
    age = event[r, j, 0]
    assert ((age >= 33) & (age <= 96)).all()
    back = history["answer"][r, j, :, 1]
    reply = np.where((back > 0) & (np.arange(10) != j[:, None]), back, 33).min(1) % 33
    summarize("history", r, j, stop[r] + age, event[r, j, 3] == 0, reply)
    future = np.load(OUT / "delayreply-local.npy")
    death = np.load(OUT / "outcomes-local.npz")["when"]
    r, j = np.where(h[:, -1, :, 5] > 0)
    seen = np.load(OUT / "pastview-local.npz")["possible"][r, -1, :, j]
    hidden = ~(seen & (j[:, None] // 5 != np.arange(10) // 5)).any(1)
    eligible = np.load(OUT / "forkpath-local.npz")["source"][r] > 0
    cache = np.load(OUT / "delayrisk-maps-local.npz")
    use = hidden & eligible & (r < n)
    np.testing.assert_array_equal([r[use], j[use]], [cache["r"], cache["j"]])
    t, _, num, _, ally, _ = future[r, j].T
    for sample, select in dict(forward=num == 1, preplant=eligible, hidden=eligible & hidden).items():
        a = select & (num == 1)
        summarize(sample, r[a], j[a], stop[r[a]] - t[a], death[r[a], j[a]] == t[a], np.where(ally[a] <= 32, ally[a], 0))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "impactcoverage.csv", index=False)
    print(
        out.query("status=='all' and (phase=='all' or (sample=='hidden' and phase=='at_least32'))")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
