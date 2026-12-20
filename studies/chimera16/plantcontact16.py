"""Prior activity of the carrier and closest players to a called site.

Use the fixed first held-map 0.60 plant alert only if outside at that time.
Nearest means directed route to the announced region. Role labels apply
at cutoff. Steps are recorded emissions. Equal alert weight before matching.
Matched arms share bins of carrier range, escort race, alive balance and
role movement. No communication or causal effect inferred.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    cache = np.load(OUT / "plantcall-maps-local.npz")
    ix = cache["ix"]
    assert (ix < len(load_forecasts()[0])).all()
    frame = d.iloc[ix].reset_index(drop=True)
    score = cache["full"][:, 1:].max(1)
    ids = frame[score >= 0.6].sort_values("seconds").drop_duplicates(["series", "demo", "round"]).index.to_numpy()
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[:, -1, :5]
    loc = ids[~(zone[ix[ids]].astype(bool) & inv[ix[ids]].astype(bool)).any(1)]
    r = ix[loc]
    site = cache["order"][loc, cache["full"][loc, 1:].argmax(1)]
    assert len(r) == 245
    a = np.arange(len(r))
    c = inv[r].argmax(1)
    live = h[r, -1, :, 5] > 0
    paths = np.load(OUT / "forkpath-local.npz")["dist"][r, site, -1, :, 0]
    other = live.copy()
    other[a, c] = False
    assert other[:, :5].any(1).all() and live[:, 5:].any(1).all()
    distance = np.where(other, paths, np.inf)
    e = distance[:, :5].argmin(1)
    k = distance[:, 5:].argmin(1) + 5
    race = paths[a, e] < paths[a, k]
    balance = np.sign(live[:, :5].sum(1) - live[:, 5:].sum(1))
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r] > 0
    sound = np.load(OUT / "demosound-local.npz")
    assert sound["available"][r].all()
    steps = sound["events"][r, -4:, :, 1, 0] > 0
    moves = np.linalg.norm(np.diff(h[r, -5:, :, :2], axis=1), axis=3)
    lead = np.load(OUT / "plantregion-local.npz")["delay"][r]
    correct = np.load(OUT / "plantfloor-local.npz")["region"][r] == site
    hit = correct & (lead <= 20)
    assert hit.sum() == 178
    win = d.win.to_numpy()[r]
    ref = np.load(OUT / "territorymix-maps-local.npz")["incumbent"][r]
    rows = []
    for sec in (1, 2):
        start = -2 * sec
        damage = h[r, start - 1, :, 5] - h[r, -1, :, 5]
        for role, slot in [("carrier", c), ("escort", e), ("ct", k)]:
            peak = moves[a, start:, slot].max(1)
            strata = pd.factorize(pd.MultiIndex.from_arrays([paths[a, c] // 500, race, balance, peak >= 70]))[0]
            for cue, flag in [
                ("fire", fire[a, start:, slot].any(1)),
                ("steps", steps[a, start:, slot].any(1)),
                ("hurt", damage[a, slot] > 0),
            ]:
                count = np.bincount(strata, weights=flag)[strata]
                ctrl = np.bincount(strata, weights=~flag)[strata]
                small = np.minimum(count, ctrl)
                for arm, wt in dict(
                    yes=flag,
                    no=~flag,
                    matched_yes=flag * small / count.clip(min=1),
                    matched_no=(~flag) * small / ctrl.clip(min=1),
                ).items():
                    if not wt.sum():
                        continue
                    w = wt / wt.sum()
                    rows.append(
                        dict(
                            seconds=sec,
                            role=role,
                            cue=cue,
                            arm=arm,
                            alerts=(w > 0).sum(),
                            series=d.iloc[r[w > 0]].series.nunique(),
                            mass=wt.sum(),
                            peak=w @ peak,
                            plant10=w @ (hit & (lead <= 10)),
                            plant20=w @ hit,
                            early=w @ (hit & (lead >= 5)),
                            forecast=w @ score[loc],
                            plant_gap=w @ (hit - score[loc]),
                            t_win=w @ win,
                            incumbent=w @ ref,
                            win_gap=w @ (win - ref),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "plantcontact.csv", index=False)


if __name__ == "__main__":
    main()
