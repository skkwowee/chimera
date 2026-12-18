"""First opposing firearm hit per recipient aged 33..96 ticks, with all replies strictly before cutoff."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, OUT, DemoParser, development, sources
from history16 import load_forecasts


def extract(job):
    path, key, rows = job
    demo = DemoParser(str(path))
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    tables = dict(demo.parse_events(["weapon_fire", "player_hurt"]))
    fire = tables["weapon_fire"]
    fire = fire[fire.weapon.str.removeprefix("weapon_").isin(GUNS)]
    hurt = tables["player_hurt"]
    hurt = hurt[hurt.dmg_health > 0].sort_values("tick", kind="stable").copy()
    hurt["gun"] = hurt.weapon.str.removeprefix("weapon_").isin(GUNS)
    roster = demo.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    event = np.zeros((len(rows), 10, 6), np.int16)
    answer = np.zeros((len(rows), 10, 10, 8), np.int16)
    race = np.zeros((len(rows), 10, 10, 5), np.int16)
    for k, ix in rows.groupby("round").indices.items():
        start, end = bounds[k - 1]
        at = roster[roster.tick == start].sort_values(["team_num", "steamid"])
        ids = pd.Index(at.steamid.astype(str))
        assert ids.is_unique and len(ids) == 10
        f = fire[(fire.tick > start) & (fire.tick <= end)]
        g = hurt[(hurt.tick > start) & (hurt.tick <= end)]
        shot = ids.get_indexer(f.user_steamid.astype(str))
        a = ids.get_indexer(g.attacker_steamid.astype(str))
        b = ids.get_indexer(g.user_steamid.astype(str))
        tick = g.tick.to_numpy(int)
        fw = f.weapon.str.removeprefix("weapon_").to_numpy()
        hw = g.weapon.str.removeprefix("weapon_").to_numpy()
        when = f.tick.to_numpy(int)
        valid = g.gun.to_numpy() & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        hp = g.health.to_numpy(int).clip(0, 100)
        head = g.hitgroup.eq("head").to_numpy()
        tied = g.duplicated(["tick", "user_steamid"], keep=False).to_numpy()
        now = start + 64 * rows.seconds.to_numpy()[ix]
        age = now[:, None] - tick[None]
        for r, e in zip(*np.where(valid[None] & (age >= 33) & (age <= 96)), strict=True):
            j = b[e]
            dest = ix[r]
            if event[dest, j, 0]:
                continue
            prior = np.flatnonzero(b[:e] == j)
            prev = hp[prior[-1]] if len(prior) else at.health.iloc[j]
            event[dest, j] = [age[r, e], a[e], prev, hp[e], head[e], tied[e]]
            dt = tick - tick[e]
            lag = when - tick[e]
            assert tick[e] + 32 < now[r]
            for p in range(5 * (j // 5), 5 * (j // 5) + 5):
                fired = lag[shot == p]
                back = dt[valid & (a == p) & (b == a[e])]
                other = dt[valid & (a == p) & (b != a[e])]

                def first(v):
                    return v[(v > 0) & (v <= 32)].min(initial=33) % 33

                incoming = dt[valid & (a == a[e]) & (b == p)]
                delay = first(incoming)
                chain = False
                if delay:
                    shots = np.unique(lag[(shot == a[e]) & (fw == hw[e]) & (lag >= 0) & (lag <= delay)])
                    chain = len(shots) >= 2 and shots[0] == 0 and shots[-1] == delay and np.diff(shots).max() <= 8
                race[dest, j, p] = [
                    hw[e] in {"ak47", "m4a1", "m4a1_silencer", "aug", "sg556", "galilar", "famas"},
                    delay,
                    first(-incoming),
                    (incoming == 0).any(),
                    chain,
                ]
                answer[dest, j, p] = [
                    first(fired),
                    first(back),
                    first(other),
                    first(-fired),
                    first(-back),
                    first(-other),
                    (fired == 0).any(),
                    (back == 0).any(),
                ]
    return rows.index.to_numpy(), event, answer, race


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    jobs = [(path, name.replace("/", "_"), d.iloc[groups[name]]) for path, name in sources() if name in groups]
    event = np.full((len(d), 10, 6), -1, np.int16)
    answer = np.zeros((len(d), 10, 10, 8), np.int16)
    race = np.zeros((len(d), 10, 10, 5), np.int16)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for ix, v, z, q in pool.map(extract, jobs):
            event[ix] = v
            answer[ix] = z
            race[ix] = q
    assert event.min() >= 0 and answer.max() <= 32
    r, j = np.where(event[:, :, 0] > 0)
    age, i, prev, left, head, tied = event[r, j].T
    counts = np.load(OUT / "fireclock-local.npz")["counts"]
    assert counts[r, 3 - age // 32, i].all()
    assert ((i // 5 != j // 5) & (age > 32) & (age <= 96)).all()
    assert (h[r, -1, j, 5] <= left).all()
    np.savez(OUT / "retaliate-local.npz", event=event, answer=answer, race=race)
    rows = []
    for name, group in [("scored", r < n), ("extra", r >= n)]:
        for key, mask in [("lethal", left == 0), ("nonlethal", left > 0), ("survivor", h[r, -1, j, 5] > 0)]:
            ok = group & mask & ~tied.astype(bool)
            direct = answer[r, j, j]
            ally = ((answer[r, j, :, 1] > 0) & (np.arange(10) != j[:, None])).any(1)
            rows.append(
                dict(
                    group=name,
                    status=key,
                    hits=ok.sum(),
                    windows=np.unique(r[ok]).size,
                    fire=(direct[ok, 0] > 0).mean(),
                    prior=(direct[ok, 3] > 0).mean(),
                    direct=(direct[ok, 1] > 0).mean(),
                    late=(direct[ok, 1] > 6).mean(),
                    helper=ally[ok].mean(),
                    elsewhere=(direct[ok, 2] > 0).mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "hitreply.csv", index=False)


if __name__ == "__main__":
    main()
