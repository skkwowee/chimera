"""Crocoite follow-up. Can displacement history explain step reports?

Development spectator sample, endpoints and exclusions from Crocoitecue.
Recover the latest injury anchor and interpolate positions only between
known past poses. Include horizontal speed, distance, vertical movement,
turning and braking over 64 ticks. Compare recent step counts (ages 0
through 31 and 0 through 7) against a disjoint earlier half second, a
different player, and histories without steps. Counts include the
current tick. Reports are not measured hearing. Position interpolation
may miss fine movement. Compare first eligible overlapping trio per round
on a fixed ordering. Resample whole series at fixed forecasts as in
Crocoite. Report gains as reference Brier minus candidate Brier.
"""

import numpy as np
import pandas as pd
from crocoitecue16 import OUT, bootstrap, design, folds, load, population, refit, window
from raspitecue16 import read


def trajectory(q, x, old):
    b = read()
    r, t = q["r"], q["t"]
    src = b["r"] * 10**7 + b["tick"]
    ix = src.searchsorted(r * 10**7 + t, side="right") - 1
    np.testing.assert_array_equal(r, b["r"][ix])
    off = b["off"]
    age = t - b["tick"][ix]
    assert np.all((age >= 0) & (age <= 56))
    roster = np.column_stack([q[k] for k in ("j", "f", "v")])

    def past(lag):
        target = age - lag
        hi = off.searchsorted(target)
        lo = np.where(off[hi] == target, hi, np.maximum(0, hi - 1))
        assert ((off[lo] <= target) & (off[hi] <= age)).all()
        fraction = ((target - off[lo]) / (off[hi] - off[lo]).clip(min=1))[:, None, None]

        def frame(at):
            return b["x"][ix[:, None], at[:, None], roster, :3].astype(float)

        return frame(lo) * (1 - fraction) + frame(hi) * fraction

    for lag, pose in ((0, x), (8, old)):
        np.testing.assert_allclose(past(lag), pose[np.arange(len(r))[:, None], roster, :3])
    xyz = np.stack([past(i) for i in range(0, 65, 8)], axis=1)
    xy = xyz[:, :, :, :2]
    speed = np.linalg.norm(np.diff(xy, axis=1), axis=3) * 8
    features = []
    for a, b in ((0, 4), (4, 8)):
        s = speed[:, a:b]
        net = np.linalg.norm(xy[:, a] - xy[:, b], axis=-1) * 2
        features.extend(
            [s.mean(1), s.max(1), net, s.mean(1) - net, (s > 120).mean(1), np.abs(xyz[:, a, :, 2] - xyz[:, b, :, 2])]
        )
    features.extend([speed[:, 0] - speed[:, 1], speed[:, 0] - speed[:, 3], speed[:, 0] <= 40, speed[:, 0] > 120])
    return np.column_stack(features)


def distant(z, q):
    r, t = q["r"], q["t"]
    a, e = window(z["raw"], r, t - 64, 32)
    _, at, s, _, _, k, _ = e.T
    age = t[a] - at
    assert np.all((age >= 32) & (age < 64))
    return np.column_stack(
        [
            np.bincount(a[(s == q[key][a]) & (k == 3) & (age < cut)], minlength=len(t))
            for key in ("j", "f", "v")
            for cut in (64, 40)
        ]
    )


def main():
    d, z = load()
    clip, _, q, x, old, y = population(d, z)
    forms, _ = design(z, q, x, old)
    track = trajectory(q, x, old)
    base = forms["fire"]
    history = np.c_[base, track]
    step = forms["cue"][:, -6:]
    distant_steps = distant(z, q)
    models = dict(
        bare=base,
        short=np.c_[base, step],
        history=history,
        recent=np.c_[history, step],
        far=np.c_[history, distant_steps],
        wrong=np.c_[history, forms["wrong_step"][:, -6:]],
        pair=np.c_[history, step[:, :4]],
        rival=np.c_[history, step[:, 4:]],
        both=np.c_[history, distant_steps, step],
    )
    tests = [
        ("short", "bare"),
        ("history", "bare"),
        ("recent", "history"),
        ("recent", "short"),
        ("recent", "far"),
        ("recent", "wrong"),
        ("pair", "history"),
        ("rival", "history"),
        ("recent", "pair"),
        ("recent", "rival"),
        ("both", "far"),
        ("both", "recent"),
    ]
    active = q["active"]
    overlap = active & (np.arange(len(active)) < len(clip["r"]))
    idx = np.flatnonzero(overlap)
    idx = idx[np.lexsort((idx, q["t"][idx], q["r"][idx]))]
    first = idx[np.r_[True, np.diff(q["r"][idx]) != 0]]
    scopes = dict(all=active, overlap=overlap, first=np.isin(np.arange(len(active)), first))
    rows = []
    group, plan = folds(d, q["r"])
    targets = {k: y[k] for k in ("counter", "safe", "win")}
    for split, cv in plan.items():
        print(split, flush=True)
        p = refit(models, targets, group, cv, True)
        for scope, mask in scopes.items():
            ci = bootstrap(d, q["r"][mask])
            for model, ref in tests:
                for target, obs in targets.items():
                    pred = p[model][target][mask]
                    loss = (pred - obs[mask]) ** 2
                    base_loss = (p[ref][target][mask] - obs[mask]) ** 2
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=model,
                            ref=ref,
                            target=target,
                            n=mask.sum(),
                            observed=obs[mask].mean(),
                            forecast=pred.mean(),
                            score=loss.mean(),
                            base=base_loss.mean(),
                            **ci(base_loss - loss),
                        )
                    )
        if split == "strict":
            diff = p["recent"]["counter"] - p["history"]["counter"]
            for hit in [True, False]:
                choices = first[(targets["counter"][first] == hit) & (step[first].sum(1) > 0)]
                i = choices[diff[choices].argmin()]
                game = d.iloc[q["r"][i]]
                print(
                    game.pair,
                    game["map"],
                    game["round"],
                    q["t"][i],
                    q["j"][i],
                    q["f"][i],
                    q["v"][i],
                    step[i],
                    hit,
                    p["history"]["counter"][i],
                    p["recent"]["counter"][i],
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitefirecue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
