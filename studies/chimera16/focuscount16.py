"""Run with blindguard16.py --focus. Distinguish repeated one-way links from additional visible enemies."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from retaliatescore16 import evaluate
from social16 import peer_index


def audit(d, base, pre, event, pack, r, t, e, a, peer, live, view, hazard, h=None, diagnostic=None):
    n = len(load_forecasts()[0])
    s = np.arange(10)
    b = t - 4
    opposing = s // 5 == a[:, None] // 5
    direct = view[r, t, e, :] & opposing
    mutual = direct & view[r, t, :, e]
    one = (direct & ~mutual).sum(1)
    both = mutual.sum(1)
    assert (one >= 1).all() and (one + both == hazard).all()
    _, inv, rep = np.unique(np.c_[r, t, e], axis=0, return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(rep[inv], one)
    _, idx, times = np.unique(np.c_[r, e], axis=0, return_inverse=True, return_counts=True)
    other = (view[r, t, peer, :] & opposing).sum(1)
    swap = peer != e
    team = (s // 5 == e[:, None] // 5) & live[r, t]
    links = view[r, t] & team[:, :, None] & opposing[:, None, :]
    targets = links.any(1).sum(1)
    observers = links.any(2).sum(1)
    pooled = links.sum((1, 2))
    unit = np.ones(len(r))
    controls = dict(base=base, common=base)
    for name, z in dict(
        original=hazard,
        duplicate=unit,
        extra=hazard - 1,
        once=hazard / one,
        extra_once=(hazard - 1) / one,
        player=hazard / times[idx],
        oneway=one - 1,
        mutual=both,
        matched=hazard * swap,
        rotate=other * swap,
        total=pooled,
    ).items():
        controls[name] = np.c_[base, pack(z)]
    if h is None:
        evaluate(d, controls, pre, event, "focuscount.csv", sensitivity=True)
    # Clip and prior discharge counts at the same half-second endpoint. No earlier fire bin for b=0.
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, b].transpose(2, 0, 1)
    shots = np.load(OUT / "fireclock-local.npz")["counts"][r, (b - 1).clip(min=0)]
    row = np.arange(len(r))
    usable = (item >= 4) & (ammo >= 0) & (reload == 0) & team
    capacity = np.minimum(1, ammo.clip(min=0) / (shots + 1)) * usable
    match = usable & (item == item[row, e, None])
    alt = peer_index(match)[row, e]
    valid = (alt != e) & (b > 0)
    ready = capacity[row, e]
    rotated = capacity[row, alt]
    common = np.c_[
        base,
        pack(
            1 / one,
            targets / one,
            observers / one,
            pooled / one,
            (b > 0) * shots[row, e],
            usable[row, e],
            item[row, e] == 4,
        ),
    ]
    if h is not None:
        from focushealth16 import run

        run(d, h, pre, event, common, pack, r, t, e, a, direct, one, hazard, other, diagnostic)
        return
    tests = dict(base=base, common=common)
    for name, z in dict(
        raw=hazard,
        extra=hazard - 1,
        once=(hazard - 1) / one,
        mutual=both,
        oneway=one - 1,
        peer=other,
        capable=(hazard - 1) * ready * (b > 0),
        matched=(hazard - 1) * ready * valid,
        rotated=(hazard - 1) * rotated * valid,
    ).items():
        tests[name] = np.c_[common, pack(z)]
    evaluate(d, tests, pre, event, "focusadjust.csv", sensitivity=True)
    # Distinguish extra targets from repeated observations and clip assignment.
    spare = (ammo > 10) & usable
    width = (hazard - 1) / one
    mean = (links & view[r, t].swapaxes(1, 2)).sum((1, 2)) / team.sum(1)
    fixed = np.c_[common, pack(width, spare[row, e] / one, spare.sum(1) / one, valid / one, mean / one)]
    checks = dict(base=common, common=fixed)
    for name, z in dict(
        fresh=width * spare[row, e],
        actual=width * spare[row, e] * valid,
        alternate=width * spare[row, alt] * valid,
        limited=width * usable[row, e] * ~spare[row, e],
        reciprocal=both / one,
        residual=(both - mean) / one,
        latest=width * (b == 4),
        past=width * (b < 4),
        normalized=(hazard - 1) / times[idx],
    ).items():
        checks[name] = np.c_[fixed, pack(z)]
    evaluate(d, checks, pre, event, "focusclip.csv", sensitivity=True)
    rows = []
    for group, g in [("scored", r < n), ("extra", r >= n)]:
        for label, mask in dict(all=one >= 1, multiple=hazard > 1, oneway=one > 1, mutual=both > 0).items():
            q = g & pre[r] & mask
            rows.append(
                dict(
                    group=group,
                    scope=label,
                    links=q.sum(),
                    observer_frames=np.unique(inv[q]).size,
                    windows=np.unique(r[q]).size,
                    rotatable=(q & swap).sum(),
                    different=(q & (hazard != other)).sum(),
                    capacity_swaps=(q & valid).sum(),
                    changed_clip=(q & valid & (spare[row, e] != spare[row, alt])).sum(),
                    changed_capacity=(q & valid & (ready != rotated)).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "focuscoverage.csv", index=False)


if __name__ == "__main__":
    raise SystemExit("Run blindguard16.py --focus")
