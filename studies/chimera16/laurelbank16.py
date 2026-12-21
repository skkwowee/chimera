"""Laurel. Empirical firing clocks before an injury is required.

One forecast per Iroko preplant pause, ten player slots. Extract at
most three distinct past gun emission ticks per slot over the last
second. Keep both gaps if in 3..16 ticks. Model the next emission in
one of eight ticks, or none by then. Short rounds still count.

Start with time elapsed since last shot, capped at nine ticks. Add held
weapon family, then primary/switch cooldown bucket from the pause.
Period adds latest inter-shot interval. Sequence adds the preceding
one. Rhythm uses the intervals and weapon family without cooldown.
Each deeper distribution has pseudocount 20 from the preceding level.
Histograms fit on outer training slots only. For every lookup remove
the queried series at every level, including the smoothing parents,
so training rows cannot use their own history of future shot labels.
Inputs use past emissions and current demo fields. The attack timer
is an estimated cooldown, never an observed future firing time.
"""

import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from costhurt16 import family
from history16 import OUT, development
from irokobank16 import BANK
from reticleboard16 import clocks

FILE = OUT / "laurelbank-local.npz"


def path(s):
    return OUT / f"laurelbank-{s}-local.npz"


def ages(t):
    e = np.load(OUT / "popfire-local.npz")["events"]
    gun = e[(e[:, 5] == 2) & (e[:, 4] == 1) & (e[:, 2] >= 0)]
    lo, hi = np.searchsorted(gun[:, 0], [t["g"], t["g"] + 1])
    old = np.full((len(lo), 10, 3), 999)
    future = np.full((len(lo), 10), 999)
    for r, (a, b) in enumerate(zip(lo, hi, strict=True)):
        tick, i = gun[a:b, 1:3].T
        lag = tick - t["clock"][r]
        after = (lag > 0) & (lag <= 192)
        np.minimum.at(future[r], i[after], lag[after])
        before = (lag <= 0) & (lag > -64)
        for j in np.unique(i[before]):
            seq = np.unique(-lag[before & (i == j)])[:3]
            old[r, j, : len(seq)] = seq
    np.testing.assert_array_equal(t["when"], future)
    np.testing.assert_array_equal(old[:, :, 0] < 999, t["action"][..., [0, 4]].any(2))
    return old


def sample(t):
    age = ages(t)
    live = t["live"]
    r = t["r"]
    with np.load(OUT / "costhurt-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        weapon = family(f["held"]).astype(int)
    with np.load(OUT / "reticleraw-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        current = f["x"][:, -1]
    wait = clocks(current)
    # Positive half ticks are rounded upward, all lags beyond eight
    # are one category. Missing primary and switch data get a separate bin.
    delay = np.where(np.isfinite(wait), np.ceil(wait).clip(0, 9), 10).astype(int)
    gap = np.diff(age, axis=2)
    last, previous = np.where((gap >= 3) & (gap <= 16), gap, 0).transpose(2, 0, 1)
    shot = t["when"]
    onset = shot.min(1)
    assert not (shot[~live] <= 8).any()
    first = np.where(onset > 8, 11, np.where((shot == onset[:, None]).sum(1) > 1, 10, shot.argmin(1)))
    fired = age[:, :, 0] < 999
    recent = (fired & live).any(1)
    clean = ~t["action"][..., [2, 3, 6, 7]].any((1, 2))
    return dict(
        r=r,
        ages=age,
        weapon=weapon,
        delay=delay,
        last=last,
        previous=previous,
        target=shot.clip(1, 9) - 1,
        first=first,
        clean=clean,
        recent=recent,
    )


def histogram(t, z, d, s):
    train, hold = folds(d, t["r"], s)
    i, j = np.where(t["live"])
    series = pd.factorize(d.series.iloc[t["r"]])[0]
    own = series[i]
    timer = z["delay"][i, j]
    age = z["ages"][i, j, 0].clip(max=9)
    family = age * 9 + z["weapon"][i, j]
    clock = family * 11 + timer
    last = z["last"][i, j]
    prev = z["previous"][i, j]
    period = clock * 17 + last
    seq = period * 17 + prev
    raw = family * 17 + last
    count = series.max() + 1
    # The index for all levels is shared. Construct it without targets.
    code, first, index = np.unique(seq * count + own, return_index=True, return_inverse=True)
    reverse = np.zeros_like(t["live"], int)
    reverse[i, j] = index
    target = z["target"][i, j]

    def table(node, parent=None):
        key = pd.factorize(node)[0]
        joint = pd.factorize(key * count + own)[0]
        group, local = key[first], joint[first]
        assert (group[index] == key).all() and (local[index] == joint).all()
        a, b = key * 9 + target, joint * 9 + target
        x, y = (key.max() + 1) * 9, (joint.max() + 1) * 9
        result = np.zeros((len(train), len(code), 9), "f")
        for f, tr in enumerate(train):
            keep = tr[i]
            all_count = np.bincount(a[keep], minlength=x).reshape(-1, 9)[group]
            minus = np.bincount(b[keep], minlength=y).reshape(-1, 9)[local]
            n = all_count - minus
            assert n.min() >= 0
            if f == 0:
                for pos in (0, len(code) // 2, len(code) - 1):
                    allowed = keep & (own != own[first[pos]]) & (key == group[pos])
                    np.testing.assert_array_equal(n[pos], np.bincount(target[allowed], minlength=9))
            p = n + (0.25 if parent is None else parent[f] * 20.0)
            result[f] = p / p.sum(1, keepdims=True)
        np.testing.assert_allclose(result.sum(2), 1.0, atol=3e-7)
        return result

    age_law = table(age)
    family_law = table(family, age_law)
    timer_law = table(clock, family_law)
    latest = table(period, timer_law)
    sequence = table(seq, latest)
    rhythm = table(raw * 17 + prev, table(raw, family_law))
    np.savez(
        path(s),
        r=t["r"],
        lookup=reverse,
        train=train,
        hold=hold,
        age=age_law,
        family=family_law,
        timer=timer_law,
        period=latest,
        sequence=sequence,
        rhythm=rhythm,
    )
    print(s, sequence.shape, flush=True)


def main():
    with np.load(BANK) as f:
        t = dict(f)
    z = sample(t)
    np.savez(FILE, **z)
    d = development()[0]
    print(np.bincount(z["first"][z["recent"] & z["clean"]]), flush=True)
    for s in SPLITS:
        histogram(t, z, d, s)


if __name__ == "__main__":
    main()
