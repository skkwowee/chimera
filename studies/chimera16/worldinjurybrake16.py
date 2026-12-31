"""Forecast the first geometric reopening within 32 ticks of confirmed cover. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldinjuryreopen16 import OUT, blocked, data, evaluate, fit, follow
from worldlinkorder16 import rotate


def test(d, z, ix, x, a, b, t, stop, pose, bank, escape, cover, log, *, extension=None):
    assert escape.sum() == 312
    quiet = escape
    if extension is not None:
        escape = cover <= 32
    code, event = follow(d, z, ix, x, a, b, t, stop, pose, escape, cover, log)
    e = np.flatnonzero(escape)
    d = d.loc[escape].reset_index(drop=True)
    code, event, cover, t, a, b, x = [v[e] for v in (code, event, cover, t, a, b, x)]
    code[event > cover + 32] = 1
    assert not (code == 7).any()
    print("half second", np.bincount(code))
    t = t + cover

    def at(offset):
        loc = np.searchsorted(z["off"], cover + offset)
        np.testing.assert_array_equal(z["off"][loc], cover + offset)
        return z["x"][ix[e], loc]

    now, prev, old = [at(h) for h in (0, -8, -16)]
    n = len(d)
    r = np.arange(n)

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    def velocity(end, start):
        v = end[:, :, :2] - start[:, :, :2]
        v *= np.minimum(1, 35 / norm(v).clip(1))[:, :, None]
        v[start[:, :, 5] <= 0] = 0
        return v

    vel = velocity(now, prev)
    own = vel[r, b]
    prior = velocity(prev, old)[r, b]
    peer = rotate(now[:, :, 5] > 0)[r, b]
    speed = norm(own)
    victim = now[r, b]
    shooter = now[r, a]
    back = x[r, b, :2] - victim[:, :2]
    toward = (own * back).sum(1) / norm(back).clip(1) / 35
    reversal = -(own * prior).sum(1) / (norm(prior).clip(4) * 35)
    brake = (norm(prior) - speed) / 35
    base = np.c_[
        np.ones(n),
        cover / 32,
        victim[:, 5] / 100,
        victim[:, 11],
        norm(back) / 70,
        speed / 35,
        norm(shooter[:, :2] - victim[:, :2]) / 1000,
        norm(vel[r, a]) / 35,
    ]
    paths = np.stack([own, -own, vel[r, peer]], 1)[:, :, None] * np.arange(1, 5)[None, None, :, None]
    probe = np.repeat(victim[:, None], 13, axis=1)
    probe[:, 1:, :2] += paths.reshape(n, 12, 2)
    opened = np.stack([~blocked(d, s, probe) for s in [x[r, a], shooter]], 2)
    assert not opened[:, 0].any()
    fraction = opened[:, 1:].reshape(n, 3, 4, 2).mean(2)
    bank = dict(
        base=base,
        brake=np.c_[base, brake],
        turn=np.c_[base, brake, toward, reversal],
        motion=np.c_[base, fraction[:, 0]],
        reverse=np.c_[base, fraction[:, 1]],
        peer=np.c_[base, fraction[:, 2]],
    )
    tasks = dict(either=np.isin(code, [2, 3, 4]), original=np.isin(code, [2, 4]), moving=np.isin(code, [3, 4]))
    # Earlier openings remain competing negatives at the forecast origin.
    tasks["delayed"] = tasks["either"] & (event - cover >= 16)
    if extension is not None:
        return extension(d, z, ix[e], t, cover, event, a, b, x, now, prev, log, quiet[e], bank, tasks)
    pairs = (
        [(k, "rate") for k in bank]
        + [(k, "base") for k in bank if k != "base"]
        + [("turn", "brake"), ("motion", "reverse"), ("motion", "peer")]
    )
    score_models(d, t, cover, event, bank, tasks, pairs, "worldinjurybrake16")


def score_models(d, t, cover, event, bank, tasks, pairs, prefix):
    n = len(d)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    total = np.bincount(ids, weights=wt)
    names = d.pair.str.split("|", regex=False)
    output = []
    calls = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, label in tasks.items():
            preds = {k: fit(v, label, None, ids, masks=masks, sample_weight=wt) for k, v in bank.items()}
            rate = np.zeros(n)
            for tr, te in masks:
                rate[te] = np.average(label[tr], weights=wt[tr])
            preds["rate"] = rate
            for model, ref in pairs:
                loss = (preds[model] - label) ** 2
                other = (preds[ref] - label) ** 2
                diff = loss - other
                sums = np.bincount(ids, weights=wt * diff)
                low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
                output.append(
                    dict(
                        split=split,
                        task=task,
                        model=model,
                        ref=ref,
                        n=len(d),
                        rounds=rounds.max() + 1,
                        positive=label.sum(),
                        brier=wt @ loss / wt.sum(),
                        reference=wt @ other / wt.sum(),
                        delta=wt @ diff / wt.sum(),
                        low=low,
                        high=high,
                    )
                )
            if task == "winner":
                continue  # No event lead for round outcome.
            for name, score in preds.items():
                for cut in [0.05, 0.1, 0.2, 0.4]:
                    ix0 = np.flatnonzero(score >= cut)
                    order = ix0[np.lexsort((-score[ix0], t[ix0], rounds[ix0]))]
                    take = order[np.unique(rounds[order], return_index=True)[1]]
                    good = take[label[take]]
                    stamp = event[task] if isinstance(event, dict) else event
                    entry = stamp[good] - cover[good]
                    calls.append(
                        dict(
                            split=split,
                            task=task,
                            model=name,
                            cut=cut,
                            positive_rounds=len(np.unique(rounds[label])),
                            calls=len(take),
                            correct=len(good),
                            false=len(take) - len(good),
                            expected=score[take].sum(),
                            lead_s=np.median(entry) / 64 if len(good) else None,
                            lead_quarter=(entry >= 16).sum(),
                        )
                    )
        print(split, flush=True)
    for tag, values in dict(scores=output, calls=calls).items():
        pd.DataFrame(values).to_csv(OUT / f"{prefix}_{tag}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=test))
