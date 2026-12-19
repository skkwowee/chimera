"""Run blindguard16.py --health. All HP changes end at the forecast."""

import numpy as np
from retaliatescore16 import evaluate


def run(d, h, pre, event, common, pack, r, t, e, a, direct, one, hazard, other, diagnostic=None):
    row = np.arange(len(r))
    hp = h[r, t + 8, :, 5]
    end = h[r, -1, :, 5]
    loss = hp - end
    assert (loss >= 0).all() and not loss[t == 8].any()
    own = loss[row, e]
    target = loss[row, a]
    dead = end[row, e] == 0
    died = end[row, a] == 0
    affected = (direct & (loss > 0)).any(1)
    kills = (direct & (end == 0)).sum(1)
    prior = t < 8
    extra = (hazard - 1) / one
    assert not (dead & ~prior).any()
    # Endpoint controls do not reveal other visible opponents.
    base = common
    fixed = np.c_[base, pack(own / 100 / one, target / 100, dead / one, died, (8 - t) / 4 / one)]
    models = dict(base=base, common=fixed)
    for name, z in dict(
        width=extra,
        earlier=extra * prior,
        current=extra * ~prior,
        recent=extra * (t == 7),
        older=extra * (t <= 6),
        survivor=extra * ~dead,
        dead=extra * dead,
        lost_target=extra * (kills > 0),
        all_live=extra * ~dead * (kills == 0),
        stable=extra * prior * (own == 0) * ~affected,
        damage=extra * ((own > 0) | affected),
        other=(other > 1) / one,
    ).items():
        models[name] = np.c_[fixed, pack(z)]
    if diagnostic is None:
        evaluate(d, models, pre, event, "focushealth.csv", sensitivity=True)
    # Tighter controls reveal the fate of the full visible set including mutual contacts.
    full = np.c_[fixed, pack(affected / one, kills / one, (direct * loss).sum(1) / 100 / one)]
    checks = dict(base=fixed, common=full)
    for name, z in dict(
        width=extra,
        past=extra * prior,
        survivor=extra * ~dead,
        current=extra * ~prior,
        mutual=(hazard - one) / one,
        multiple=(hazard > 1) / one,
    ).items():
        checks[name] = np.c_[full, pack(z)]
    if diagnostic is not None:
        return diagnostic(d, checks, pre, event, np.bincount(r[hazard > 1], minlength=len(d)) > 0)
    evaluate(d, checks, pre, event, "focusfate.csv", sensitivity=True)
