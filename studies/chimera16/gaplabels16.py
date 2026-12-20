"""Audit gapname development label attrition and repeated future shots.

These are available training pools before fold exclusions. First discharge
must be unique. Count exclusions in order, and separately count independent
flags for unique shots. A shot key is round, absolute round tick and actor.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    live = h[:, -1, :, 5] > 0
    r = np.flatnonzero((live.reshape(-1, 2, 5).sum(2) >= 2).all(1) & ~fire[:, -1].any(1))
    scored = r < len(load_forecasts()[0])
    np.testing.assert_array_equal(r[scored], np.load(OUT / "gapwarning-maps-local.npz")["r"])
    f = d.iloc[r]
    rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    shots = np.load(OUT / "nextfire-local.npy")[r]
    shots = np.where(shots > 0, shots, 193)
    hit = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    hit = np.where(hit > 0, hit, 193)
    first = shots.min(1)
    damage = hit.min((1, 2))
    actor = shots.argmin(1)
    target = hit.min(2).argmin(1)
    tied = (shots == first[:, None]).sum(1) > 1
    pairtie = (hit == damage[:, None, None]).sum((1, 2)) > 1
    unique = (first <= 192) & ~tied
    good = unique & (first >= 32) & (first <= damage) & (damage <= 192) & ~pairtie & (actor == target)
    reason = np.select(
        [first > 192, tied, first < 32, damage > 192, damage < first, pairtie, actor != target],
        ["no_shot", "shot_tie", "under32", "no_damage", "damage_earlier", "damage_tie", "other_shooter"],
        default="strict",
    )
    assert np.array_equal(reason == "strict", good)
    keys = pd.MultiIndex.from_arrays([rd, f.seconds.to_numpy() * 64 + first, actor])
    ident = pd.factorize(keys)[0]
    rows = []
    for name, m in dict(scored=scored, extra=~scored).items():
        freq = np.bincount(ident[unique & m], minlength=len(keys))
        pos = np.bincount(ident[good & m], minlength=len(keys))
        masks = dict(
            all=m,
            unique=unique,
            timely_unique=unique & (first >= 32),
            any_no_damage=unique & (damage > 192),
            any_damage_tie=unique & (damage <= 192) & pairtie,
            any_other=unique & (damage <= 192) & ~pairtie & (actor != target),
            **{
                key: reason == key
                for key in [
                    "no_shot",
                    "shot_tie",
                    "under32",
                    "no_damage",
                    "damage_earlier",
                    "damage_tie",
                    "other_shooter",
                    "strict",
                ]
            },
        )
        for key, mask in masks.items():
            use = m & mask
            ids = ident[use & unique]
            sizes = np.bincount(ids)
            sizes = sizes[sizes > 0]
            rows.append(
                dict(
                    pool=name,
                    group=key,
                    windows=use.sum(),
                    rounds=np.unique(rd[use]).size,
                    series=f.series.iloc[use].nunique(),
                    unique_shot_windows=len(ids),
                    distinct_shots=len(sizes),
                    once=(sizes == 1).sum(),
                    twice=(sizes == 2).sum(),
                    three_plus=(sizes >= 3).sum(),
                    max_windows=sizes.max(initial=0),
                    extra_windows=len(ids) - len(sizes),
                    repeated_in_unique_pool=(freq[np.unique(ids)] > 1).sum(),
                    shared_strict_excluded=(
                        (pos[np.unique(ids)] > 0) & (freq[np.unique(ids)] > pos[np.unique(ids)])
                    ).sum(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaplabels.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
