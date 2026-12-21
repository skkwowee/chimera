"""Cutoff-only weapon and aim state on the development preplant clocks.

Use raw game_time differences to avoid absolute server ticks as
predictors. The parser reports the primary timer in roughly 128
counts per second on these replays. Keep its offset as a testable
proxy. A separate next-fire label audits timing without entering
the saved predictors. Optional arguments are shard and total shards.
"""

import sys

import numpy as np
import pandas as pd
from fireclock16 import DemoParser, sources
from history16 import OUT, development
from volleygrid16 import read

FIELDS = [
    "game_time",
    "shots_fired",
    "accuracy_penalty",
    "next_primary_attack_tick",
    "CCSPlayerPawn.CCSPlayer_WeaponServices.m_flNextAttack",
    "Weapon.m_flRecoilIndex",
    "Weapon.m_fLastShotTime",
    "CCSPlayerPawn.m_flVelocityModifier",
    "CCSPlayerPawn.m_aimPunchTickBase",
    "flash_duration",
    "is_scoped",
    "duck_amount",
    "yaw",
    "pitch",
    "X",
    "Y",
    "Z",
]
LAGS = np.array([32, 16, 8, 4, 2, 1, 0])


def extract(path, key, d, h):
    start = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"][:, 0]
    ticks = start[d["round"].to_numpy() - 1, None] + 64 * d.seconds.to_numpy(int)[:, None] - LAGS
    parser = DemoParser(str(path))
    roster = parser.parse_ticks(
        ["health", "team_num", "aim_punch_angle", *FIELDS], ticks=np.unique(np.r_[start, ticks.ravel()]).tolist()
    )
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    missing = set(FIELDS) - set(roster)
    assert missing <= {FIELDS[8]}, missing
    for col in missing:
        roster[col] = np.nan
    if "aim_punch_angle" not in roster:
        roster["aim_punch_angle"] = None
    punch = np.stack(
        [a[:2] if isinstance(a, (list, np.ndarray, tuple)) else [0.0, 0.0] for a in roster.aim_punch_angle]
    )
    roster["px"], roster["py"] = punch.T
    cols = FIELDS + ["px", "py", "health"]
    result = np.zeros((len(d), len(LAGS), 10, len(cols)), "f")
    for rnd, ix in d.groupby("round").indices.items():
        freeze = roster.loc[start[rnd - 1]]
        players = [j for team in (2, 3) for j in sorted(freeze.index[(freeze.team_num == team) & (freeze.health > 0)])]
        assert len(players) == 10
        q = roster[cols].reindex(pd.MultiIndex.from_product([ticks[ix].ravel(), players]))
        result[ix] = q.to_numpy(dtype="f", na_value=np.nan).reshape(len(ix), len(LAGS), 10, -1)
    np.testing.assert_array_equal(result[:, -1, :, -1], h[:, -1, :, 5])
    return result


def main(shard=0, total=1):
    d, h, _, _ = development()
    r = read()["r"]
    names = d.series.astype(str) + "/" + d.demo
    local = OUT / "reticleraw_local"
    local.mkdir(exist_ok=True)
    rows = d.iloc[r].groupby(names.iloc[r].to_numpy()).indices
    paths = {key: path for path, key in sources() if key in rows}
    assert len(paths) == len(rows) == 83
    combined = np.zeros((len(r), len(LAGS), 10, len(FIELDS) + 3), "f")
    for j, name in enumerate(sorted(paths)):
        if j % total != shard:
            continue
        group = rows[name]
        ix = r[group]
        key = name.replace("/", "_")
        file = local / (key + ".npz")
        if not file.exists():
            raw = extract(paths[name], key, d.iloc[ix], h[ix])
            tmp = file.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, r=ix, x=raw)
            tmp.replace(file)
        with np.load(file) as f:
            np.testing.assert_array_equal(f["r"], ix)
            combined[group] = f["x"]
        if j // total % 5 == 0:
            print(j, flush=True)
    if total != 1:
        return
    now = combined[:, -1]
    np.testing.assert_array_equal(now[:, :, -1], h[r, -1, :, 5])
    live = now[:, :, -1] > 0
    np.testing.assert_allclose(now[:, :, 14:17][live], h[r, -1, :, :3][live], atol=0.01)
    np.savez(OUT / "reticleraw-local.npz", r=r, x=combined)
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    held = live & (hand[:, :, 0] >= 4) & (hand[:, :, 1] > 0) & (hand[:, :, 2] == 0)
    game = now[:, :, 0]
    primary = now[:, :, 3] / 2 - game * 64
    switch = (now[:, :, 4] - game) * 64
    # Use this independent archive strictly to score the above timers.
    next_shot = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r]
    records = []
    for name, delta in dict(primary=primary, switch=switch, either=np.maximum(primary, switch)).items():
        for lo, hi in [(-1e9, 0), (0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 1e9)]:
            m = held & (delta > lo) & (delta <= hi)
            q = np.where(next_shot[m] > 0, next_shot[m], 193)
            records.append(
                dict(
                    timer=name,
                    lo=lo,
                    hi=hi,
                    n=m.sum(),
                    available=np.isfinite(delta[held]).sum(),
                    all_held=held.sum(),
                    fire4=(q <= 4).sum(),
                    fire8=(q <= 8).sum(),
                    fire16=(q <= 16).sum(),
                    fire64=(q <= 64).sum(),
                    before=((q < delta[m] - 1) & (q < 193)).sum(),
                    firing=(q < 193).sum(),
                )
            )
    df = pd.DataFrame(records)
    df.to_csv(OUT / "reticleraw.csv", index=False)
    print(df.tail(7).to_string(index=False))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
