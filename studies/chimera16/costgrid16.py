"""What follows a first damaging firearm hit? Development outcomes only.

Start a two-second window at the earliest opposing firearm damage
within three seconds of each preplant cutoff. Record which members of
each first pair die by the end, from any cause. A death on the first
hit tick qualifies. Round end is absorbing. Simultaneous first links
share mass on the same clock. This describes a sequence, not a causal
attribution to the first shooter. No future event is a predictor.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts


def read():
    with np.load(OUT / "costgrid-local.npz") as f:
        return dict(f)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "edgeboard-labels-local.npz") as f:
        r = f["r"]
        time = f["first"].astype(int)
        mass = f["y"]
    with np.load(OUT / "outcomes-local.npz") as f:
        when = f["when"][r].astype(int)
        who = f["who"][r].astype(int)
    stop = round_limits(d)[r]
    when = np.where(when > 0, when, 999)
    np.testing.assert_array_equal(r, np.flatnonzero(~h[:, -1, :, 13].any(1)))
    obs = mass > 0
    hit = time <= 192
    assert np.all(time[hit] <= stop[hit])
    assert not (obs & ((when[:, I] < time[:, None]) | (when[:, J] < time[:, None]))).any()
    late = time + 128
    assert late[hit].max() <= 320

    def fate(delay):
        limit = time[:, None] + delay
        return obs.astype(int) * ((when[:, J] <= limit).astype(int) + 2 * (when[:, I] <= limit))

    code = fate(128)
    immediate = fate(0)
    dead = (when <= late[:, None]) & hit[:, None]
    count = dead.reshape(len(r), 2, 5).sum(2)
    net = count[:, 1] - count[:, 0]
    credit = obs & (who[:, J] == I) & dead[:, J]
    traded = (
        credit
        & dead[:, I]
        & (when[:, I] > when[:, J])
        & (who[:, I] >= 0)
        & (who[:, I] // 5 == J // 5)
        & (who[:, I] != J)
    )
    unique = obs.sum(1) == 1
    first_death = when.min(1)
    np.savez(
        OUT / "costgrid-local.npz",
        r=r,
        time=time,
        mass=mass,
        hit=hit,
        unique=unique,
        code=code,
        immediate=immediate,
        credit=credit,
        traded=traded,
        net=net,
        when=when,
        who=who,
        stop=stop,
    )
    i, k = np.nonzero(obs)
    assert np.allclose(mass.sum(1), hit)
    won = d.win.to_numpy()[r[i]] == (I[k] < 5)
    favorable = net[i] * np.where(I[k] < 5, 1, -1)
    rows = []
    for key, test in dict(
        all=hit,
        core=hit & (r < n),
        extra=hit & (r >= n),
        early=time <= 64,
        late=hit & (time > 64),
        unique=unique,
        ties=hit & ~unique,
        full=hit & (stop >= late),
        no_prior=hit & (first_death >= time),
    ).items():
        for label, c in [("all", -1), ("survive", 0), ("target", 1), ("shooter", 2), ("both", 3)]:
            sel = test[i] & ((code[i, k] == c) | (c < 0))
            if not sel.any():
                continue
            a, b = i[sel], k[sel]
            w = mass[a, b]
            total = w.sum()
            w = w / total
            rows.append(
                dict(
                    scope=key,
                    fate=label,
                    n=test.sum(),
                    links=len(a),
                    mass=total,
                    rate=total / test.sum(),
                    winner=w @ won[sel],
                    target_instant=w @ (immediate[a, b] % 2 == 1),
                    credited=w @ credit[a, b],
                    trade=w @ traded[a, b],
                    shooter_advantage=w @ (favorable[sel] > 0),
                    even=w @ (favorable[sel] == 0),
                    short=w @ (stop[a] < late[a]),
                    prior_death=w @ (first_death[a] < time[a]),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "costgrid.csv", index=False)
    print(df.head().round(4).to_string(index=False))


if __name__ == "__main__":
    main()
