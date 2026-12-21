"""Osier. Fixed held development forecasts. Separate early and late calls.

The primary is delayed death Brier, averaged within pause over live
slots, then over all pauses. Early death remains a negative. HP is
first firearm damage dealt or taken, with simultaneous events assigned
to dealt. Multiclass Brier sums categories. No probe selects a row by
a future outcome. Subgroups with actor masks give each represented
pause equal weight. Bin calibration pools slots. Bootstrap whole series,
holding predictions fixed. No validation or confirmation data.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from irokobank16 import BANK
from merantibank16 import FILE
from merantiscore16 import actual, expand
from nyssabank16 import FILE as EXTRA
from nyssanet16 import path as previous
from osierbank16 import FILE as CUES
from osiernet16 import MAIN, SPLITS, TEST, path
from rotateroute16 import bootstrap


def read(t, s, key):
    legacy = key == "nyssa"
    src = previous(s, "full") if legacy else path(s, "sequence" if key in ("direct", "binary") else key)
    with np.load(src) as f:
        np.testing.assert_array_equal(t["r"], f["r"])
        v = f["pred"].astype(float)
    if key == "binary":
        return dict(slot_die=v[:, 21:31], second=v[:, 87:98])
    if key == "direct":
        phase = v[:, 108:128].reshape(-1, 10, 2)
        return dict(slot_late=phase[..., 1], slot_early=phase[..., 0], slot_die=phase.sum(2), second=v[:, 87:98])
    p = expand(v[:, :7], v[:, 7:20], v[:, 20], v[:, 77:87], v[:, 31:41], v[:, 41:62])
    p["second"] = v[:, 66:77]
    if not legacy:
        p["slot_late"] = v[:, 98:108]
        p["slot_early"] = p["slot_die"] - p["slot_late"]
        q = v[:, 128:168].reshape(-1, 10, 4)
        p["slot_contact"] = np.concatenate([1 - q.sum(2, keepdims=True), q], 2)
        p["slot_dealt"] = q[..., 2]
        p["slot_taken"] = q[..., 3]
        p["slot_later"] = q[..., 2:].sum(2)
    return p


def score(d, t, g, h, b, y, s, rows):
    r = t["r"]
    live = t["live"]
    x = np.arange(len(r))
    fired = (t["action"][..., [0, 4]].sum(2) * live).any(1)
    damage = t["action"][..., [2, 3, 6, 7]].any((1, 2))
    quiet = ~t["state"][..., 9].any((1, 2)) & ~fired & ~damage
    seen = b["track"][..., 4].reshape(-1, 10, 5, 4) > 0
    switch = (seen.any(3).sum(2) > 1) & (seen.sum(2).max(2) <= 1)
    sight = seen.any((2, 3))
    step = t["heard"][:, :, 0].any(2)
    gun = t["heard"][:, :, 1].any(2)
    groups = dict(
        all=x, quiet=x[quiet], active=x[fired & ~damage], first=first(t["g"], t["clock"], -x), five=x[live.all(1)]
    )
    masks = dict(incoming=sight, switch=switch, step=step & ~gun & ~sight & live, gun=gun & ~step & ~sight & live)
    loss = {}
    for key in MAIN + ("direct", "binary", "nyssa") + (TEST if s == "strict" else ()):
        p = read(t, s, key)
        if s == "strict" and key == "sequence":
            np.savez(OUT / "osierscore-local.npz", r=r, **p)
        cost = {}
        for goal, u in p.items():
            z = y[goal]
            assert u.shape == z.shape and u.min() > -1.0e-5 and u.max() <= 1.00001
            err = (u - z) ** 2
            if goal.startswith("slot_"):
                if u.ndim == 3:
                    np.testing.assert_allclose(u.sum(2), 1, atol=2.0e-6)
                    err = err.sum(2)
                else:
                    assert not u[~live].any()
                for tag, mask in masks.items():
                    cost[(tag, goal)] = (err * mask).sum(1) / mask.sum(1).clip(min=1)
                err = (err * live).sum(1) / live.sum(1)
            elif u.ndim == 2:
                np.testing.assert_allclose(u.sum(1), 1, atol=2.0e-6)
                err = err.sum(1)
            if goal in ("slot_die", "slot_late", "slot_dealt", "slot_taken", "slot_later", "win", "trade", "death"):
                if u.ndim == 1:
                    a, z0 = u, z
                else:
                    a, z0 = u[live], z[live]
                delta = np.bincount((a * 10).astype(int).clip(0, 9), a - z0)
                rows.append(
                    dict(
                        split=s,
                        scope="cal",
                        model=key,
                        task=goal,
                        n=len(a),
                        forecast=a.mean(),
                        rate=z0.mean(),
                        ece=abs(delta).sum() / len(a),
                        nll=-np.log(np.where(z0 > 0, a, 1 - a).clip(1.0e-7, 1)).mean(),
                    )
                )
            cost[("all", goal)] = err
        loss[key] = cost
    for tag, mask in masks.items():
        assert not (mask & ~live).any()
        groups[tag] = x[(mask & live).any(1)]
    for name, idx in groups.items():
        if len(idx) < 25:
            continue
        boot = bootstrap(d, r[idx])
        for ref, cost in loss.items():
            if ref == "sequence":
                continue
            for (group, goal), err in cost.items():
                if group != (name if name in masks else "all"):
                    continue
                if name != "all" and goal not in ("slot_die", "slot_late", "slot_contact", "slot_later", "path", "win"):
                    continue
                if (
                    name != "all"
                    and ref in TEST
                    and (name not in masks or ref not in ("silent", "wrong", "permute", "step", "gun"))
                ):
                    continue
                a = err[idx]
                pred = loss["sequence"][(group, goal)][idx]
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task=goal,
                        model="sequence",
                        ref=ref,
                        n=len(a),
                        base=a.mean(),
                        score=pred.mean(),
                        **boot(a - pred),
                    )
                )


def main():
    d = development()[0]
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(FILE) as f:
        g = dict(f)
    with np.load(EXTRA) as f:
        h = dict(f)
    with np.load(CUES) as f:
        b = dict(f)
    for a in (g, h, b):
        np.testing.assert_array_equal(t["r"], a["r"])
    y = actual(t, g)
    y.update(
        second=np.eye(11)[h["second"]],
        slot_late=b["late"],
        slot_early=g["lag"] <= 64,
        slot_contact=np.eye(5)[b["label"]],
        slot_dealt=b["label"] == 3,
        slot_taken=b["label"] == 4,
        slot_later=b["label"] >= 3,
    )
    rows = []
    for s in SPLITS:
        score(d, t, g, h, b, y, s, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "osierscore.csv", index=False, float_format="%.9f")
    print(table.query("scope=='all' and task=='slot_late' and ref=='direct'").dropna(axis=1).to_string(index=False))


if __name__ == "__main__":
    main()
