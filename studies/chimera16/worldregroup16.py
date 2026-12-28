"""Movement after opening gun kills in intact 5v4s. Development only."""

import numpy as np
import pandas as pd
from history16 import development
from scipy.special import expit
from worldinjuryturn16 import OUT, compare, fit, folds, load_forecasts


def main(extension=None):
    with np.load(OUT / "exactfield-local.npz") as f:
        t = dict(f)
    d = development()[0]
    ix = np.flatnonzero(t["age"] == 64)
    first = np.flatnonzero(t["age"] == 0)[t["g"][ix]]
    r, k, x, tags = [t[key][ix] for key in ["r", "k", "now", "tags"]]
    np.testing.assert_array_equal(r, t["r"][first])
    assert len(np.unique(r)) == len(r)
    q = np.arange(len(r))
    side = np.where(k < 5, 1, -1)
    live = x[:, :, 5] > 0
    own = np.arange(10) // 5 == k[:, None] // 5
    ally = np.where(own & (np.arange(10) != k[:, None]))[1].reshape(-1, 4)
    foe = np.where(~own & live)[1].reshape(-1, 4)
    old = t["now"][first, :, :3]
    pos = x[:, :, :3]

    def norm(a):
        return np.linalg.norm(a, axis=-1)

    def slots(arr, s):
        return arr[q[:, None], s]

    delta = pos - old
    center = old[q, k, None]
    threat = slots(old, foe) - center
    nearest = threat[q, norm(threat).argmin(1)]
    retreat = -(delta[q, k] * nearest).sum(1) / norm(nearest).clip(1) / 150
    dist = norm(slots(pos, ally) - pos[q, k, None])
    old_dist = norm(slots(old, ally) - center)
    toward = (old_dist - norm(slots(pos, ally) - center)) / 150
    near = np.exp(-dist / 600)
    speed = norm(slots(delta, ally)) / 150

    def projection(change):
        return (old_dist - norm(slots(old, ally) + change - center)) / 150

    wrong = projection(np.roll(slots(delta, ally), 1, axis=1))

    def geometry(ids):
        line = t["wall"][ids] & ~t["smoke"][ids]
        mask = (np.arange(10)[:, None] // 5 != np.arange(10) // 5) & live[:, None, :] & live[:, :, None]
        clear = line & mask & (t["now"][ids, :, 14, None] < 0.1)
        aim = clear * np.exp(-t["angle"][ids] / 16)
        return np.c_[
            clear[q, k].sum(1),
            clear[q, :, k].sum(1),
            aim[q, k].max(1),
            aim[q, :, k].max(1),
            (aim * own[:, :, None]).max((1, 2)),
            (aim * ~own[:, :, None]).max((1, 2)),
            (clear & own[:, :, None]).sum((1, 2)),
            (clear & ~own[:, :, None]).sum((1, 2)),
        ]

    sign = live * np.where(own, 1, -1)
    cues = np.log1p(t["cues"][ix, 0])
    state = np.c_[
        np.ones(len(q)),
        side,
        t["clock"][ix] / 100,
        (sign * x[:, :, 5]).sum(1) / 100,
        (sign * x[:, :, 7]).sum(1) / 4500,
        x[q, k, 5] / 100,
        x[q, k, 7] / 4500,
        x[q, k, 8].clip(0, 30) / 30,
        cues[q, k],
        (sign[:, :, None] * cues).sum(1),
        near.max(1),
        near.mean(1),
        np.exp(-norm(slots(pos, foe) - pos[q, k, None]) / 600).max(1),
        geometry(ix),
    ]
    movement = np.c_[
        state,
        geometry(first),
        norm(nearest) / 1000,
        old_dist.min(1) / 1000,
        norm(delta[q, k]) / 150,
        retreat,
        speed.mean(1),
        speed.max(1),
    ]

    def augment(toward):
        closest = (near * toward).max(1)
        return np.c_[movement, toward.max(1), toward.mean(1), closest, closest * retreat, toward.max(1) * retreat]

    bank = dict(state=state, motion=movement, full=augment(toward), wrong=augment(wrong))
    a, b, lag = tags.T
    event = (lag > 64) & (lag <= 320)
    equal = event & (b // 5 == k // 5)
    trade = equal & (b == k)
    extend = event & ~equal
    assert not ((lag >= 0) & ~event).any()
    win = (d.win.to_numpy()[r] == (k < 5)).astype(float)
    if extension is not None:
        return extension(t, d, ix, first, r, k, q, ally, foe, movement, tags, win)
    labels = dict(equal=equal, trade=trade, extend=extend, winner=win)
    rows = []
    calls = []
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), use)
        assert not (train & test).any()
        fold = test.argmax(0)
        scores = {}
        for name, features in bank.items():
            forecasts = []
            for label in labels.values():
                co = np.vstack(
                    [
                        fit(features, 0.998 * label + 0.001, q, train[l : l + 5].astype(float), True, pen=30)
                        for l in range(0, len(train), 5)
                    ]
                )
                forecasts.append(expit((features * co[fold]).sum(1)))
            p = np.column_stack(forecasts)
            scores[name] = (p - np.column_stack(list(labels.values()))) ** 2
            for group, mask in dict(
                all=use,
                ct=use & (k >= 5),
                retreat=use & (retreat > 0.3),
                supported=use & (retreat > 0.3) & (toward.max(1) > 0.3),
                alone=use & (retreat > 0.3) & (toward.max(1) <= 0.3),
            ).items():
                take = mask & (p[:, 0] >= 0.4)
                ok = take & equal
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        group=group,
                        reads=mask.sum(),
                        events=equal[mask].sum(),
                        expected=p[mask, 0].sum(),
                        trades=trade[mask].sum(),
                        wins=win[mask].sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        forecast=p[take, 0].sum(),
                        half=(ok & (lag >= 96)).sum(),
                    )
                )
        for group, mask in dict(all=use, ct=use & (k >= 5), retreat=use & (retreat > 0.3)).items():
            compare(
                rows,
                d,
                r,
                mask,
                64,
                group,
                split,
                scores,
                [("full", "state"), ("full", "motion"), ("full", "wrong"), ("motion", "state")],
                list(labels),
            )
        print(split, calls[-10], flush=True)
    for suffix, data in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(data).to_csv(OUT / f"worldregroup16_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
