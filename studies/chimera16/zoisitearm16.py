"""Zoisite. Verify timer refresh at three injury ages.

All development clocks have fields for current gun and its state 16
ticks earlier. Rebuild the injury-only baseline with the identical
cohort. At +16 and +32 merely count down the original timer in
Stale, even if the player has shot again. Check agreement with
Estuary where it exists. Future shots are an audit and never
used as features. Spectator only.
"""

import numpy as np
import pandas as pd
from clinozoisitearm16 import FAMILY, shots
from clinozoisitearm16 import align as prior
from zoisitekit16 import BANK, OUT, load


def read(z):
    with np.load(BANK) as f:
        for c in ("r", "v", "tick", "age"):
            np.testing.assert_array_equal(z[c], f[c])
        raw = f["x"]
        name = f["items"][f["code"]]
    return raw, name


def align(z, stale=False):
    raw, name = read(z)
    if stale:
        ix = np.flatnonzero(z["age"] == 0)
        key = pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v")])
        loc = key[ix].get_indexer(key)
        assert loc.min() >= 0
        raw = raw[ix[loc]]
        name = name[ix[loc]]
    gun = name[:, 1]
    now = np.nan_to_num(raw[:, 1])
    old = np.nan_to_num(raw[:, 0])
    use = z["ten_live"]
    family = np.stack([np.isin(gun, g) for g in FAMILY], 2)
    loaded = use & family.any(2) & (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    primary = raw[:, 1, :, 3] / 2 - raw[:, 1, :, 0] * 64
    switch = (raw[:, 1, :, 4] - raw[:, 1, :, 0]) * 64
    wait = np.maximum(np.nan_to_num(primary), np.nan_to_num(switch)).clip(0, 128)
    different = name[:, 1] != name[:, 0]
    match = np.ones(len(use), bool)
    ready = np.stack([loaded, now[:, :, 9] > 0, (now[:, :, 8] <= 3) & loaded, now[:, :, 8].clip(0, 35) / 35], 2)
    left = (wait - z["age"][:, None] * stale).clip(0, 128)
    delay = np.stack(
        [
            left / 64,
            (left > 0) & loaded,
            (left > 8) & loaded,
            (left > 32) & loaded,
            np.exp(-left / 6) * loaded,
            different,
        ],
        2,
    )
    firing = np.stack(
        [
            now[:, :, 1].clip(0, 12) / 12,
            now[:, :, 2].clip(0, 1),
            now[:, :, 5].clip(0, 12) / 12,
            now[:, :, 7].clip(0, 1),
            now[:, :, 1] > old[:, :, 1],
            (now[:, :, 1] > 0) & loaded,
        ],
        2,
    )
    extra = np.concatenate([family, ready, delay, firing], 2).astype("f") * use[:, :, None]
    assert np.isfinite(extra).all() and extra.shape[-1] == 24
    return dict(match=match, extra=extra, wait=np.where(use, left, 0), gun=np.where(use, gun, ""), loaded=loaded & use)


def main():
    z = load()
    fresh = align(z)
    stale = align(z, True)
    earlier = prior(z)
    available = earlier["match"]
    for k in ("wait", "loaded", "gun", "extra"):
        np.testing.assert_array_equal(stale[k][available], earlier[k][available])
        m = z["age"] == 0
        np.testing.assert_array_equal(stale[k][m], fresh[k][m])
    first = shots(z)
    rows = []
    for a in (0, 16, 32):
        m = (z["age"] == a)[:, None] & z["ten_live"]
        for k, u in (("stale", stale), ("fresh", fresh)):
            locked = u["loaded"] & (u["wait"] > 32)
            for tag, g in dict(
                all=m,
                locked=m & locked,
                new=m & locked & ~(stale["loaded"] & (stale["wait"] > 32)),
                changed=m & (fresh["gun"] != stale["gun"]),
            ).items():
                rows.append(
                    dict(
                        age=a,
                        model=k,
                        scope=tag,
                        n=g.sum(),
                        fire=(first[g] <= 32).sum(),
                        early=((first < u["wait"] - 1) & u["loaded"] & g).sum(),
                        shot2=(first[g] <= 128).sum(),
                        death=z["ten_y"][:, :, 2][g].sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "zoisitearm.csv", index=False)
    print(out.query("age==32 and scope in ['locked','new']").to_string(index=False))


if __name__ == "__main__":
    main()
