"""Enstatite. How predictable are gun deaths with no outgoing damage?

Score per living actor at the quarter-second pause. Repeated shots
and earlier wounds do not change eligibility. First picks the first
eligible actor in local order at the first qualifying reading per
round. Compare the learned associations against the product of the
same two predicted marginals. Also import Augite's killer estimate
and Hedenbergite's first outgoing target. The latter approximates
killer-priority attribution if the player hit another enemy first.
Hold both outside marginals fixed using iterative proportional
fitting. No validation data. Spectator replay only.
"""

import numpy as np
import pandas as pd
from aegirinescore16 import OUT, assess_one, bank, development, exposure, loadkit, local, models, read
from augitereply16 import FILE as PRIOR
from enstatiteexchange16 import FILE, exchange
from enstatitefan16 import geometry, reverse, side
from hedenbergitemodel16 import FILE as OUTGOING
from hedenbergitemodel16 import history


def conditions(z, m):
    b = bank(z)
    kit = loadkit(z)
    risk, gap, backup = exposure(z, b, kit)
    v = b["base"]
    visible = reverse(side(v, 27, 53)) > 0
    wide = geometry(z) <= np.cos(np.deg2rad(30))
    spread = (wide & risk[:, :, :, None] & risk[:, :, None, :] & ~np.eye(5, dtype=bool)).any((2, 3))
    live = np.concatenate([b["possible"].any(2), b["possible"].any(1)], 1)
    shot, _, hurt, _ = history(z)
    killer = local(z) == z["killer"][:, None]
    flashed = side(v, 11, 37).max(2) > 0
    foot = side(b["cue"], 0, 6).max(2) > 0
    gun = side(b["cue"], 3, 9).max(2) > 0
    now = risk.sum(2)
    masks = dict(
        live=live,
        killer=killer,
        other=~killer,
        single=now == 1,
        cross=now >= 2,
        wide=spread,
        hidden=~visible.any(2),
        gap=gap.any(2),
        backup=backup.any(2),
        flash=flashed,
        miss=(shot < 16) & (hurt >= 16),
        foot=foot,
        gun=gun,
    )
    return {k: (a & live)[m] for k, a in masks.items()}


def terms(q):
    d = q[:, :, :5]
    k = d.sum(3)
    name = d[:, :, :, 5]
    same = np.diagonal(d[:, :, :, :5], axis1=2, axis2=3)
    other = k - name - same
    return dict(
        joint=q.reshape(len(q), 10, 36),
        death=k.sum(2),
        killer=k,
        named=name,
        empty=name.sum(2),
        other=other.sum(2),
        same=same.sum(2),
        untouched=(k - same).sum(2),
        hit=q[:, :, :, :5].sum((2, 3)),
        fate=np.stack([name.sum(2), same.sum(2), other.sum(2), q[:, :, 5, :5].sum(2), q[:, :, 5, 5]], 2),
    )


def scale(q, a, b):
    v = q.astype(float)
    for step in range(128):
        v *= (a / v.sum(3).clip(1e-35))[..., None]
        v *= (b / v.sum(2).clip(1e-35))[:, :, None, :]
        if step in (3, 7, 15, 31, 63) and np.max(abs(v.sum(3) - a)) < 1e-7:
            break
    np.testing.assert_allclose(v.sum(3), a, atol=1e-6)
    np.testing.assert_allclose(v.sum(2), b, atol=1e-6)
    return v


def prior(z, m, s):
    old = models(PRIOR, z, m, s)["split"].astype(float)
    k = old[:, :, 10:20].reshape(-1, 10, 5, 2).sum(3)
    a = np.concatenate([k, (1 - k.sum(2, keepdims=True)).clip(0, 1)], 2)
    out = models(OUTGOING, z, m, s)["countdown"].astype(float)
    b = np.concatenate([out[:, :, 6:21].reshape(-1, 10, 5, 3).sum(3), out[:, :, 21:22]], 2)
    return a / a.sum(2, keepdims=True), b / b.sum(2, keepdims=True)


def forecasts(z, m, s):
    raw = models(FILE, z, m, s)
    p = raw["flat"].astype(float)
    raw["within"] = p.sum(3, keepdims=True) * p.sum(2, keepdims=True)
    a, b = prior(z, m, s)
    raw["product"] = a[..., None] * b[:, :, None, :]
    raw["match"] = scale(p, a, b)
    raw["augite"] = p * (a / p.sum(3).clip(1e-35))[..., None]
    return raw


def assess(rows, z, m, fr, s, masks, actual, pred, key):
    for tag, h in masks.items():
        if s != "strict" and tag not in ("live", "cross"):
            continue
        i, j = np.where(h)
        here = dict(r=z["r"][m][i])
        frame = fr.iloc[i].reset_index(drop=True)
        for task, a in actual.items():
            if tag != "live" and task not in ("joint", "death", "empty", "other"):
                continue
            if tag not in ("live", "cross", "killer", "single") and task != "empty":
                continue
            q = {k: v[task][i, j] for k, v in pred.items()}
            assess_one(rows, here, frame, s, np.ones(len(i), bool), tag, task, a[i, j], q, key)


def report(y, death, shot, hit, t, masks):
    a = terms(y)
    for tag, h in masks.items():
        print(
            tag,
            h.sum(),
            {k: round(float(v[h].sum()), 2) for k, v in a.items() if v.ndim == 2},
            "silent",
            ((shot == 999) & (death < 999) & h).sum(),
            flush=True,
        )
    first = hit.min(2)
    matched = np.where(t < 999, hit, 999).min(2)
    print(
        "priority changes",
        ((first < matched) & (matched < 999)).sum(),
        "ties",
        ((matched == death) & (death < 999)).sum(),
        flush=True,
    )


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    masks = conditions(z, m)
    record = [x[m] for x in exchange(z)]
    report(*record, masks)
    actual = terms(record[0])
    rows = []
    for s in ("strict", "teams", "maps"):
        raw = forecasts(z, m, s)
        pred = {k: terms(v) for k, v in raw.items()}
        assess(rows, z, m, fr, s, masks, actual, pred, "flat")
        assess(
            rows,
            z,
            m,
            fr,
            s,
            {"live": masks["live"]},
            actual,
            {k: pred[k] for k in ("match", "product", "augite")},
            "match",
        )
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "enstatitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
