"""Future labels only. Capture repeated return hits after a unique first attacker."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, DemoParser, sources
from history16 import OUT, development, load_forecasts


def extract(job):
    path, key, rows = job
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    demo = DemoParser(str(path))
    ev = demo.parse_event("player_hurt")
    ev = ev[(ev.dmg_health > 0) & ev.weapon.str.removeprefix("weapon_").isin(GUNS)].sort_values("tick")
    roster = demo.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[roster.team_num.isin([2, 3]) & (roster.health > 0)]
    z = np.zeros((len(rows), 10, 6), np.int16)
    for k, ix in rows.groupby("round").indices.items():
        s, e = bounds[k - 1]
        ids = pd.Index(roster[roster.tick == s].sort_values(["team_num", "steamid"]).steamid.astype(str))
        assert len(ids) == 10 and ids.is_unique
        f = ev[(ev.tick > s) & (ev.tick <= e)]
        a = ids.get_indexer(f.attacker_steamid.astype(str))
        b = ids.get_indexer(f.user_steamid.astype(str))
        valid = (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        t = f.tick.to_numpy(int)[valid]
        a, b = a[valid], b[valid]
        for row in ix:
            now = s + int(64 * rows.seconds.iloc[row])
            for target in np.unique(b[(t > now) & (t <= now + 128)]):
                at = t[(t > now) & (b == target)].min()
                shooters = np.unique(a[(t == at) & (b == target)])
                src = shooters[0]
                own = a == target
                ally = (a // 5 == target // 5) & ~own
                same = b == src

                def first(mask, t=t, at=at):
                    lag = t[mask] - at
                    return lag[(lag > 0) & (lag <= 128)].min(initial=129) % 129

                z[row, target] = [
                    at - now,
                    src,
                    len(shooters),
                    first(own & same),
                    first(ally & same),
                    first((own | ally) & ~same),
                ]
    return rows.index.to_numpy(), z


def main():
    d, h, _, _ = development()
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    jobs = [(path, name.replace("/", "_"), d.iloc[groups[name]]) for path, name in sources() if name in groups]
    z = np.full((len(d), 10, 6), -1, np.int16)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for idx, v in pool.map(extract, jobs):
            z[idx] = v
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[..., 0]
    tick = np.where(gun > 0, gun, 999).min(1)
    np.testing.assert_array_equal(z[..., 0], np.where(tick <= 128, tick, 0))
    assert z.min() >= 0
    np.save(OUT / "delayreply-local.npy", z)
    summary(d, h, z)


def summary(d, h, z):
    n = len(load_forecasts()[0])
    with np.load(OUT / "delayrisk-maps-local.npz") as data:
        r, j = data["r"], data["j"]
    assert r.max() < n
    t, src, num, own, ally, other = z[r, j].T
    hit = num == 1
    win = d.win.to_numpy()[r] == (j < 5)
    ref = np.load(OUT / "territorymix-maps-local.npz")["incumbent"][r]
    p = np.where(j < 5, ref, 1 - ref)
    rows = []
    for sec in (1, 2):
        selfhit, helped, elsewhere = [(v > 0) & (v <= 64 * sec) for v in (own, ally, other)]
        for name, mask in dict(
            hit=hit,
            tie=num > 1,
            self_only=selfhit & ~helped,
            ally_only=helped & ~selfhit,
            both=helped & selfhit,
            elsewhere=~(selfhit | helped) & elsewhere,
            none=~(selfhit | helped | elsewhere),
            unanswered=~(selfhit | helped),
        ).items():
            g = mask if name == "tie" else mask & hit
            rows.append(
                dict(
                    seconds=sec,
                    group=name,
                    players=g.sum(),
                    windows=len(np.unique(r[g])),
                    side_wins=win[g].sum(),
                    observed=win[g].mean() if g.any() else np.nan,
                    forecast=p[g].mean() if g.any() else np.nan,
                )
            )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "delayreply.csv", index=False)


if __name__ == "__main__":
    main()
