"""Can another projected duel offer one second of replay camera lead?

Reuse the time and coverage of each original gaplanehold16 'both' alert.
One player stays on camera. A replacement must be a gaplaneally16 candidate
with a projected opening against that player, so all current static rays
are obstructed. The eye control instead uses gaplaneally16's existing
current-sight switch. These are development-only spectator comparisons.

Estimate P(first damage at 1-3 s) directly, or multiply the cached P(hit
by 3 s) by a fold-specific P(lead >=1 s | hit). Damage can go either way.
Earlier damage between another pair does not invalidate a timely hit.
Count those cases separately. A hybrid defaults to the current-sight switch
unless a projected teammate beats the original pair's direct score by the
specified margin. Each series bootstrap holds forecasts fixed.
"""

import numpy as np
import pandas as pd
from gaplaneally16 import candidates, first_choice
from gaplanehold16 import paths, transfer
from gaplanesmoke16 import design
from gaplead16 import fit, joint
from history16 import OUT, development, folds, load_forecasts


def key(r, a, b):
    return 100 * r + 10 * np.minimum(a, b) + np.maximum(a, b)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, a, b, _, fields, _, _ = design(d, h)
    active, static, projected = paths(h, r, a, b)
    state = np.c_[fields["current"], active, static]
    features = joint(np.c_[state, projected], r, a, b)
    keys = key(r, a, b)
    assert (np.diff(keys) > 0).all()
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:, :, :, 0]
    ticks = np.where((gun > 0) & (gun <= 192), gun, 193)
    first = ticks.min((1, 2))
    lead = np.minimum(ticks[r, a, b], ticks[r, b, a])
    hit = lead <= 192
    timely = hit & (lead >= 64)
    output = []
    for split in ("maps", "teams", "extra"):
        with np.load(OUT / f"gaplaneally-{split}-local.npz") as z:
            row, i, j, ei, ej, eye = [z[k] for k in ("r", "i", "j", "alt_i", "alt_j", "switched")]
        original = np.searchsorted(keys, key(row, i, j))
        np.testing.assert_array_equal(keys[original], key(row, i, j))
        group = pd.factorize(d.series.iloc[row])[0]
        m = group.max() + 1
        boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
        lane, k, enemy = candidates(h, row, i, j)[:3]
        options = key(row[lane], k, enemy)
        valid = np.isin(options, keys)
        lane = lane[valid]
        alternate = np.searchsorted(keys, options[valid])
        assert (r[alternate] == row[lane]).all() and (alternate != original[lane]).all()
        test = r >= n if split == "extra" else r < n
        probability = np.full(len(r), np.nan)
        with np.load(OUT / f"gaplanehold-{split}-local.npz") as z:
            np.testing.assert_array_equal(keys[test], key(z["r"], z["i"], z["j"]))
            probability[test] = z["both"]
        assert (probability[original] >= 0.5).all()
        partitions = transfer(d, n) if split == "extra" else folds(d, split == "maps")
        scores = {k: np.full(len(r), np.nan) for k in ("direct", "static_gate", "gate")}
        for _, name, tr, te in partitions:
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train, check = np.isin(r, tr), np.isin(r, te)
            if not check.any():
                continue
            assert np.isnan(scores["gate"][check]).all()
            scores["direct"][check] = fit(features, timely, train, check)
            for model, z in (("static_gate", state), ("gate", features)):
                scores[model][check] = probability[check] * fit(z, timely, train & hit, check)
        assert all(np.array_equal(np.isfinite(p), test) for p in scores.values())
        scores["balanced"] = (scores["gate"] + probability) / 2
        scores["any3"] = probability
        old = lead[original]
        current = np.minimum(ticks[row, ei, ej], ticks[row, ej, ei])
        assert (old <= 192).sum() == dict(maps=230, teams=228, extra=319)[split]
        assert (current <= 192).sum() == dict(maps=244, teams=243, extra=335)[split]

        def record(
            model,
            margin,
            new,
            changed,
            old=old,
            current=current,
            row=row,
            group=group,
            boot=boot,
            split=split,
            lane=lane,
        ):
            late = (new >= 64) & (new <= 192)
            previous = (old >= 64) & (old <= 192)
            prior_eye = (current >= 64) & (current <= 192)
            delta = late.astype(int) - previous
            lo, hi = np.quantile(boot @ np.bincount(group, delta), [0.025, 0.975])
            output.append(
                dict(
                    split=split,
                    model=model,
                    margin=margin,
                    calls=len(row),
                    options=np.unique(lane).size,
                    switches=changed.sum(),
                    timely=late.sum(),
                    too_late=(new < 64).sum(),
                    false_alarms=(new > 192).sum(),
                    precision=late.mean(),
                    any_precision=(new <= 192).mean(),
                    switch_timely=(changed & late).sum(),
                    switch_timely_before_original=(changed & late & (new < old)).sum(),
                    timely_first_anywhere=(late & (new == first[row])).sum(),
                    recovered=(late & ~previous).sum(),
                    lost=(~late & previous).sum(),
                    gain=delta.sum(),
                    low=lo,
                    high=hi,
                    gain_vs_eye=late.sum() - prior_eye.sum(),
                )
            )

        record("original", None, old, np.zeros(len(row), bool))
        record("eye", None, current, eye)
        for model, p in scores.items():
            top = first_choice(lane, len(row), p[alternate], np.ones(len(lane), bool))
            for margin in (0.0, 0.05, 0.1):
                chosen = original.copy()
                ok = top >= 0
                alt = alternate[top[ok]]
                changed = np.flatnonzero(ok)[p[alt] > p[original[ok]] + margin]
                chosen[changed] = alternate[top[changed]]
                record(model, margin, lead[chosen], chosen != original)
                if model == "direct":
                    hybrid = np.where(chosen != original, lead[chosen], current)
                    record("hybrid", margin, hybrid, eye | (chosen != original))
    table = pd.DataFrame(output)
    assert (table.timely + table.too_late + table.false_alarms == table.calls).all()
    table.to_csv(OUT / "gaplaneearly.csv", index=False)
    print(table[table.margin.fillna(0) == 0].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
