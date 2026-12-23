"""Pre-miss movement after a recent injury in the post-kill cohort.

Clean price fits, survival states and role-specific decay from Crocoite
order. Use the final pair of available poses through the missed shot.
Require the earlier pose at or after the last opposing firearm injury
and the injury in the preceding second. Restrict the main contrast to
living non-shooter teammates. The baseline includes number eligible,
injury recency, shift in shooter distance, speed and yaw change summed
over all teammates. Add the same movements for the eligible subset.
Wrong rotates the motion vector over available non-shooter teammates.
Permuting a singleton leaves the value unchanged. All extends the
injury mask to all living players. Restrict timing to available poses,
never impute later movements or drop clocks lacking eligible survivors.

Only scorer-side win is predicted. Equal round scores average losses
within each round. Post-hit motion need not be caused by the injury.
"""

import numpy as np
import pandas as pd
from crocoiteorderhp16 import ad, co, designs, development, g, m, mi, p, wu


def attach(base, geo):
    now = geo["x"]
    past = geo["past"]
    gap = base["pose_lag"][:, None]
    present = (gap >= 8) & (base["pose_age"][:, None] + gap <= geo["take1"] + 1) & (geo["take1"] < 64)
    den = np.maximum(gap, 1)
    i = np.arange(len(now))

    def dist(pose):
        return np.linalg.norm(pose[:, :, :2] - pose[i, geo["actor"], None, :2], axis=2)

    speed = np.linalg.norm(now[:, :, :2] - past[:, :, :2], axis=2) / den
    yaw = abs((now[:, :, 3] - past[:, :, 3] + 180) % 360 - 180) / den
    spreading = (dist(now) - dist(past)) / den
    v = np.stack([np.minimum(speed, 5), np.minimum(yaw, 12), spreading.clip(-9, 9)], axis=2)
    geo.update(eligible=present, motion=v)


def augment(z, live, core):
    side = core[:, 0, None]
    slots = np.arange(10)[None, :]
    sign = side * (2 * (slots < 5) - 1)
    actor = slots == z["actor"][:, None]
    mate = (sign > 0) & ~actor & live
    enemy = (sign < 0) & live
    pulse = np.exp(-z["take1"] / 12)
    eligible = z["eligible"]
    mask = mate & eligible
    motion = z["motion"]
    shift = mi.l.rotate(mate)
    wrong = np.take_along_axis(motion, shift[:, :, None], axis=1)

    def summarize(mask, v):
        return (mask[:, :, None] * v).sum(1)

    base = np.c_[core, (pulse * live * actor).sum(1), (pulse * mate).sum(1), -(pulse * enemy).sum(1)]
    count = np.c_[base, mask.sum(1), (pulse * mask).sum(1)]
    general = np.c_[count, summarize(mate, motion)]
    vector = summarize(mask, motion)
    allbase = np.c_[general, (eligible * live * sign).sum(1), summarize(live * sign, motion)]
    return dict(
        role=base,
        count=count,
        general=general,
        movement=np.c_[general, vector],
        speed=np.c_[general, vector[:, 0]],
        yaw=np.c_[general, vector[:, 1]],
        spread=np.c_[general, vector[:, 2]],
        wrong=np.c_[general, summarize(mask, wrong)],
        allbase=allbase,
        allplayers=np.c_[allbase, summarize(live * sign * eligible, motion)],
    )


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, banks, sub, geo = designs(base, b)
    attach(base, geo)
    for key in ("motion", "eligible"):
        sub[key] = geo[key][b["ix"]]
    extended = augment(geo, geo["active"], models["fresh"])
    temp = {}
    for j, removed in enumerate(((), ("actor",), ("priority",), ("actor", "priority"))):
        live = sub["active"].copy()
        for role in removed:
            live[np.arange(len(live)), b[role]] = False
        for key, v in augment(sub, live, banks["fresh"][:, j]).items():
            temp.setdefault(key, []).append(v)
    y = b["outcome"][:, 2]
    idx = b["ix"]
    for key, v in temp.items():
        banks[key] = np.stack(v, 1)
        np.testing.assert_allclose(extended[key][idx], banks[key][:, 0])
    models.update(extended)
    keep = ~geo["changed"].any(1)
    used = keep[idx]
    r, inv = np.unique(base["r"][idx][used], return_inverse=True)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        basic = {k: models[k] for k in ("base", "full")}
        _, state, _ = co.fit(base, b, arms, w, extra, branch["full"], basic, {k: banks[k] for k in basic}, {}, cv)
        loss = {}
        probs = {}
        for key in ["fresh", "full", *extended]:
            out = np.full(len(idx), np.nan)
            for train, test in zip(*cv, strict=True):
                te = test[idx] & used
                if not te.any():
                    continue
                estimate = wu.price(models[key], train & keep, base["y"][:, 4], 20)
                out[te] = (estimate(banks[key][te]) * state[te]).sum(1)
            probs[key] = out
            err = (out[used] - y[used]) ** 2
            assert np.isfinite(err).all()
            loss[key] = (err[:, None], (np.bincount(inv, err) / np.bincount(inv))[:, None])
        if split == "strict":
            who = np.arange(10)[None, :]
            teammate = (who // 5 == b["actor"][:, None] // 5) & (who != b["actor"][:, None])
            case = teammate & sub["active"] & sub["eligible"]
            print(
                "eligible",
                case[used].sum(),
                case[used].any(1).sum(),
                len(np.unique(base["r"][idx][used & case.any(1)])),
            )
            shift = mi.l.rotate(teammate & sub["active"])
            print("rotatable", (case[used] & (who != shift[used])).any(1).sum())
            delta = probs["movement"] - probs["general"]
            for flag in (True, False):
                candidates = np.flatnonzero(used & case.any(1) & ((delta * (2 * y - 1) > 0) == flag))
                j = candidates[np.argmax(abs(delta[candidates]))]
                row = b["frame"].iloc[j]
                print(
                    "replay",
                    row.demo,
                    row["round"],
                    b["t"][j],
                    g.slot(b["actor"][j]),
                    probs["general"][j],
                    probs["movement"][j],
                    y[j],
                    base["pose_age"][idx[j]],
                    base["pose_lag"][idx[j]],
                    [
                        (g.slot(slot), sub["take1"][j, slot] + 1, sub["motion"][j, slot])
                        for slot in np.flatnonzero(case[j])
                    ],
                )
        print(split, {k: round(v[1].mean(), 6) for k, v in loss.items()}, flush=True)
        for j, (label, ids) in enumerate([("rows", base["r"][idx][used]), ("balanced", r)]):
            for ref in ("role", "general", "movement", "allbase"):
                for key in loss:
                    if key != ref:
                        g.summarize(
                            rows,
                            d.iloc[ids].reset_index(drop=True),
                            "round",
                            split,
                            label,
                            ref + "_vs_" + key,
                            ["win"],
                            loss[ref][j],
                            loss[key][j],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepathmove.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
