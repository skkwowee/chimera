"""Tourmalinite. Which players outside the duel might reinforce?

Spectator-only first threshold crossing per development round at
+32. Highest scoring live candidate on either side breaks time ties.
Site is the side of greater current T pressure, never a future plant.
Entry and continued presence measured 1.5 s after pause. Lead is
first of three samples satisfying the event among correct forecasts.
Kill with survival and trade with survival use actual two-second
event labels. Measure first qualifying kill time on those successes.
No other player from the original duel is a candidate.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from tourmaliniteentry16 import forecasts
from tourmaliniteprice16 import OUT, actors, bank, bootstrap, common, development, joint, path, prices, read


def times(z):
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    cnt = hi - lo
    r = np.repeat(np.arange(len(lo)), cnt)
    rows = raw[np.arange(len(r)) + (lo - cnt.cumsum() + cnt)[r]]
    dt = rows[:, 1] - z["tick"][r] - 32
    i, j, gun, kind = rows[:, 2:6].T
    ok = (dt > 0) & (dt <= 128) & (kind == 1) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)

    def event(mask):
        tick = np.full((len(lo), 10), 999)
        np.minimum.at(tick, (r[mask], i[mask]), dt[mask])
        return tick

    frag = event(ok)
    return frag, event(ok & (frag[r, j.clip(0, 9)] < dt))


def lists():
    z = bank()
    route = read(z, path("strict", "route"))
    pred = actors(route)
    stalled = actors(read(z, path("strict", "stalled")))
    solo = actors(read(z, path("strict", "solo")))
    _, rate = prices(z, "strict", common(z), (3, 4, 5, 9, 10, 11))
    law, dying, _ = joint(z, route)
    z["winprob"] = rate(law, pred[:, :, 12:])
    z["risk"] = dying
    z["site"] = z["access"][:, 2, :, 0, 0]
    z["step"] = z["32_ten_sound"][:, :, 0].any((2, 3))
    z["gun"] = z["32_ten_sound"][:, :, 1].any((2, 3))
    z["screen"] = z["32_ten_view"][:, :, :, 0].any(2)
    slot = np.arange(10)[None]
    live = z["ten_live"] & (slot != z["v"][:, None]) & (slot != z["ten_k"][:, None])
    near = z["site"] >= np.exp(-1)
    diff = z["arrival"][:, :, :, 0] - z["site"][:, None]

    def at(v):
        return np.where(v & z["active"], np.array([32, 64, 96])[None, :, None], 999).min(1)

    enter = at(z["arrival"][:, :, :, 0] >= np.exp(-1))
    frag, trade = times(z)
    y = np.concatenate([z["ten_y"], z["go"]], 2)
    for name, c, cut, who, lag in [
        ("entry", 15, 0.30, live & ~near, enter),
        ("advance", 16, 0.25, live, at(diff >= 0.06)),
        ("withdraw", 17, 0.15, live, at(diff <= -0.06)),
        ("safe", 8, 0.20, live, frag),
        ("trade", 10, 0.05, live, trade),
    ]:
        p = pred[:, :, c]
        q = (stalled if c >= 12 else solo)[:, :, c]
        if name == "entry":
            _, row, slot, special = next(forecasts(z, ["strict"]))
            p, q = p.copy(), q.copy()
            p[row, slot] = special["move"]
            q[row, slot] = special["still"]
        i, j = np.where(who)
        ix = first(z["r"][i], z["tick"][i], p[i, j], p[i, j] >= cut)
        a, b = i[ix], j[ix]
        hit = y[a, b, c].astype(bool)
        assert hit.any() and (~hit).any() and (lag[a, b][hit] <= 128).all()
        yield z, name, cut, who, p, q, a, b, hit, lag[a, b]


def main():
    rows = []
    d = development()[0]
    for z, key, cut, m, p, q, i, j, hit, lag in lists():
        elig = len(np.unique(z["r"][m.any(1)]))
        prob = p[i, j]
        lag = lag[hit]
        win = (z["side"][i] == j // 5) == z["win"][i]
        rows.append(
            dict(
                task=key,
                threshold=cut,
                eligible=elig,
                calls=len(i),
                hits=hit.sum(),
                miss=(~hit).sum(),
                coverage=len(i) / elig,
                expected=prob.mean(),
                control=q[i, j].mean(),
                rate=hit.mean(),
                median=np.median(lag) / 64,
                second=(lag >= 64).sum(),
                won=win[hit].sum(),
                team_wins=win.sum(),
                **bootstrap(d, z["r"][i])(hit - prob),
            )
        )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "tourmalinitecalls.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
