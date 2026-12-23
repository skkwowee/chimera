"""Crocoite. Do fights with other opponents divert a projected helper?

Development only. Keep Carminite's quiet blocked trader-rival observations.
Select the helper with best projected angular error at +24 under current
velocity, as in Raspite. Other opponents exclude that rival. Predict
a firearm damage exchange with any other opponent through +16 ticks,
including newly acquired and continuing fights. Control the helper's
speed, deceleration, steering, weapon pose, own firing, health, recent
health loss, and geometry to the selected rival. Add other opponents'
current static lines and aim, then earlier hits and shots by edge.
Compare rotated live helpers and states 16 ticks earlier. A hot fight
requires a currently aligned edge in either direction plus a shot from
one of those two players in the last 16 ticks. The competing slot is
ranked by recent exchange, alignment with a recent shot, then maximum
line-weighted angular fit. Ties use the lowest slot. Slot accuracy is
conditional on a true exchange at the first alert of each round. Geometry cannot establish
actual perception, targeting or intent.

For moving helpers compare next interval braking, meaning at most half
the previous eight ticks' displacement with at least 12 units before
and the helper still active. Test whether discounting the predicted
helper's arrival by the held exchange risk helps over direct forecasts.
For any-helper arrivals also test a discount weighted by forecast
probability of this helper arriving first. Score the original race where
a helper must align before reverse aim or harm from the focal rival
and any competing trader event by +32. Late requires +24 or +32.
First uses the earliest blocked query per trade-rival pair. Observations
overlap and series intervals are conditional on the fitted forecasts.
Two complete evaluations share an in-memory development scan.
"""

import filecmp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import raspiteview16 as ra
from raspiteview16 import a, ar, bu, c, f, j, k, m, p, q, s, v, w

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-crocoiteview.csv"
REPORT = q.OUT / "crocoiteview.csv"
KEYS = ("exchange", "new_hit", "chosen", "ahead", "late", "brake")


def fighting(z, events):
    ids, ev = c.window(events, z["r"], z["t"] - 32, 48)
    _, tick, src, dst, gun, kind, hp = ev.T
    dt = tick - z["t"][ids]
    hit = (kind == 0) & (hp > 0) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    fired = (kind == 2) & (gun == 1) & (src >= 0)
    shape = (len(z["r"]), 10, 10)
    future = np.full(shape, 999)
    future_hits = hit & (dt > 0) & (tick < z["end"][ids])
    where = ids[future_hits], src[future_hits], dst[future_hits]
    np.minimum.at(future, where, dt[future_hits])
    history = []
    for shift in (0, 16):
        prior = (dt <= -shift) & (dt > -shift - 16)
        hh = np.full(shape, 999)
        use = prior & hit
        np.minimum.at(hh, (ids[use], src[use], dst[use]), -shift - dt[use])
        ff = np.full(shape[:2], 999)
        use = prior & fired
        np.minimum.at(ff, (ids[use], src[use]), -shift - dt[use])
        history.append((hh, ff))
    return future, history


def pressure(frame, z, bank, events, r, b, h, wrong):
    edges, poses, index, n, _ = v.matrix(frame, z, bank)
    future, history = fighting(z, events)
    slots = np.arange(10)

    def state(helper, lag):
        ages, fire = history[lag]
        tick = index[r] - 2 * n * lag
        eligible = (slots != b[:, None]) & (helper[:, None] // 5 != slots // 5) & (poses[tick, :, 5] > 0)
        out = edges[tick, helper]
        rev = edges[tick, :, helper]
        fwd = out[:, :, 3] > 0
        back = rev[:, :, 3] > 0
        ally = fire[r, helper, None]
        hostile = fire[r]
        hit = ages[r, helper]
        hurt = ages[r, :, helper]
        both = np.minimum(hit, hurt)
        event = np.minimum(ally, hostile)
        aligned = fwd | back
        hot = aligned & (event < 16)

        def peak(x):
            return np.where(eligible, x, 0).max(1)

        geometry = np.c_[
            eligible.sum(1) / 4,
            peak(out[:, :, 0]),
            peak(rev[:, :, 0]),
            peak(out[:, :, 1]),
            peak(rev[:, :, 1]),
            peak(out[:, :, 2]),
            peak(rev[:, :, 2]),
            peak(fwd),
            peak(back),
            peak(fwd & back),
            peak(out[:, :, 2] * rev[:, :, 2]),
        ]
        cues = np.c_[
            peak(hit < 16),
            peak(hurt < 16),
            peak(np.exp(-hit / 8)),
            peak(np.exp(-hurt / 8)),
            peak(np.exp(-hostile / 8) * rev[:, :, 0]),
            peak((fwd | back) & (both < 16)),
            peak(fwd & (ally < 16)),
            peak(back & (hostile < 16)),
            peak(hot),
            peak(rev[:, :, 2] * np.exp(-hostile / 8)),
        ]
        candidate = np.where(eligible, np.maximum(out[:, :, 2], rev[:, :, 2]) + hot + 2 * (both < 16), -1)
        return (
            geometry,
            cues,
            peak(hot).astype(bool),
            peak(both < 16).astype(bool),
            peak(aligned).astype(bool),
            candidate.argmax(1),
        )

    current, cues, hot, hit, on, other = state(h, 0)
    previous, past, *_ = state(h, 1)
    peer, control, *_ = state(wrong, 0)
    valid = (slots != b[:, None]) & (slots // 5 != h[:, None] // 5)
    conflict = np.where(valid, np.minimum(future[r, h], future[r, :, h]), 999)
    when = conflict.min(1)
    target = conflict.argmin(1)
    return dict(
        geometry=current,
        damage=cues,
        pressure=np.c_[current, cues],
        earlier=np.c_[previous, past],
        wrong=np.c_[peer, control],
    ), dict(
        hot=hot,
        hit=hit,
        on=on,
        other=other,
        when=when,
        target=target,
        available=current[:, 0] > 0,
        count=current[:, 0] * 4,
    )


def focal(z, bank, r, b, h):
    pose = bank[0]
    clock = z["step"][r]
    ix = z["event"][r]
    helper = pose[clock, ix, h]
    enemy = pose[clock, ix, b]
    err = j.e.angles(helper, enemy, w.h.face(helper))
    back = j.e.angles(enemy, helper, w.h.face(enemy))
    dist = c.norm(helper[:, :3] - enemy[:, :3])
    return np.c_[np.exp(-err / 10), np.exp(-back / 10), np.exp(-dist / 950), err.clip(max=90) / 90]


def estimate(table, y, demo, plan, valid):
    out = np.zeros_like(y)
    for use, columns in ((np.ones(len(y), bool), slice(0, 5)), (valid, slice(5, 6))):
        stats = p.summarise(table, y[:, columns], demo, use)
        for train, test in zip(*plan, strict=True):
            keep = test[demo]
            if keep.any():
                out[keep, columns] = s.transfer(table[keep], stats[train].sum(0)).clip(0, 1)
    return out


def adjust(raw):
    for key in ("pressure", "base", "wrong", "earlier"):
        prob = raw[key][:, 0]
        pred = raw["base"].copy()
        pred[:, 2] = raw["base"][:, 2] * (1 - prob)
        pred[:, 3] = np.maximum(0, raw["base"][:, 3] - prob * raw["base"][:, 2])
        pred[:, 4] = raw["base"][:, 4] * (1 - prob)
        raw["adjust_" + key] = pred
    pred = raw["compact"].copy()
    pred[:, 3] = np.maximum(0, pred[:, 3] - raw["pressure"][:, 0] * raw["base"][:, 2])
    pred[:, 4] *= 1 - raw["pressure"][:, 0]
    raw["adjust_compact"] = pred


def compare(out, frame, y, split, raw, groups, valid):
    pairs = dict(
        pressure=["base", "geometry", "damage", "earlier", "wrong"],
        geometry=["base"],
        adjust_pressure=["base", "adjust_base", "adjust_earlier", "adjust_wrong", "pressure"],
        adjust_compact=["compact"],
    )
    losses = {name: (pred - y) ** 2 for name, pred in raw.items()}
    for scope, mask in groups.items():
        for moving in (True, False):
            ids = np.flatnonzero(mask & valid if moving else mask)
            if len(ids) < 20:
                continue
            rows = []
            diffs = []
            for key, refs in pairs.items():
                for ref in refs:
                    for i, label in enumerate(KEYS):
                        if moving != (label == "brake"):
                            continue
                        if key.startswith("adjust") and (i < 2 or moving or (key == "adjust_compact" and i == 2)):
                            continue
                        if scope != "all" and (key, ref) not in (
                            ("pressure", "base"),
                            ("pressure", "wrong"),
                            ("pressure", "earlier"),
                            ("adjust_pressure", "base"),
                            ("adjust_compact", "compact"),
                        ):
                            continue
                        if scope != "all" and label == "new_hit":
                            continue
                        loss = losses[key][ids, i]
                        base = losses[ref][ids, i]
                        diffs.append(base - loss)
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                task=label,
                                model=key,
                                ref=ref,
                                n=len(ids),
                                positive=y[ids, i].sum(),
                                observed=y[ids, i].mean(),
                                forecast=raw[key][ids, i].mean(),
                                score=loss.mean(),
                                base=base.mean(),
                                gain=diffs[-1].mean(),
                            )
                        )
            ci = c.intervals(frame.iloc[ids], np.ones(len(ids)), np.column_stack(diffs))
            for i, row in enumerate(rows):
                out.append(dict(**row, series_low=ci["series_low"][i], series_high=ci["series_high"][i]))


def audit(out, sub, z, r, b, h, y, raw, groups, meta, x, valid, now, after):
    win = sub.win.to_numpy() == (z["b"][r] < 5)
    for scope, mask in groups.items():
        for i, key in enumerate((*KEYS, "win")):
            ids = np.flatnonzero(mask & valid if key == "brake" else mask)
            if len(ids) < 10:
                continue
            actual = win[ids] if key == "win" else y[ids, i]
            ci = c.intervals(sub.iloc[ids], np.ones(len(ids)), actual[:, None])
            out.append(
                dict(
                    split="observed",
                    scope=scope,
                    model="replay",
                    task=key,
                    n=len(ids),
                    positive=actual.sum(),
                    observed=actual.mean(),
                    series_low=ci["series_low"][0],
                    series_high=ci["series_high"][0],
                )
            )
    for name in ("base", "pressure"):
        for task, col in (("exchange", 0), ("brake", 5)):
            for cut in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                pred = raw[name][:, col]
                allowed = valid if task == "brake" else np.ones(len(valid), bool)
                ids = np.flatnonzero(allowed & (pred >= cut))
                if len(ids) < 10:
                    continue
                ids = ids[np.lexsort((-pred[ids], z["t"][r[ids]], z["r"][r[ids]]))]
                ids = ids[np.unique(z["r"][r[ids]], return_index=True)[1]]
                if len(ids) < 8:
                    continue
                yes = ids[y[ids, col] == 1]
                ci = c.intervals(sub.iloc[ids], np.ones(len(ids)), y[ids, col, None])
                multi = yes[x["count"][yes] > 1]
                out.append(
                    dict(
                        split="alert",
                        scope="first",
                        task=task,
                        model=name,
                        n=len(ids),
                        cut=cut,
                        options=len(multi) if task == "exchange" else None,
                        identified=(x["target"][multi] == x["other"][multi]).sum() if task == "exchange" else None,
                        chance=(1 / x["count"][multi]).sum() if task == "exchange" else None,
                        positive=len(yes),
                        forecast=pred[ids].mean(),
                        observed=len(yes) / len(ids),
                        series_low=ci["series_low"][0],
                        series_high=ci["series_high"][0],
                        lead=(np.median(x["when"][yes]) / 64 if len(yes) else None) if task == "exchange" else 0.125,
                    )
                )
    for tag, mask in (("engaged", x["hot"]), ("fresh", ~x["hit"]), ("moving", valid)):
        for good in (True, False):
            ok = np.flatnonzero(mask & (y[:, 0] == good))
            if not len(ok):
                continue
            ii = ok[(raw["pressure"][ok, 0] - raw["base"][ok, 0]).argmax()]
            f = sub.iloc[ii]
            print(
                "case",
                tag,
                good,
                f.pair,
                f["map"],
                f["round"],
                z["t"][r[ii]],
                "trader helper foe",
                z["b"][r[ii]],
                h[ii],
                b[ii],
                "other",
                x["other"][ii],
                "future",
                x["target"][ii],
                "dt",
                x["when"][ii],
                "speed",
                now[r[ii], h[ii]],
                after[r[ii], h[ii]],
                "prob",
                np.round([raw[name][ii, 0] for name in ("base", "pressure", "wrong")], 3),
                "arrival",
                meta["helper_time"][ii],
                "win",
                int(win[ii]),
            )


def evaluate(pack, dest):
    start = time.monotonic()
    d, events = pack[:2]
    frame, z, bank, memory = m.prepare(*pack)
    _, times = m.transitions(z, events, bank)
    r, b, features, sets, clocks = m.inputs(frame, z, bank, memory, events)
    dt, cause = p.compete(z, events, r, b, times)
    data, support = v.align(frame, z, bank, events, r, b, features, sets)
    snap, projection, meta = k.paths(frame, z, bank, r, b, support)
    prior, harm = k.hits(z, events)
    use = sets["quiet_off"] & meta["valid"] & ~prior[r, b] & ~meta["threat"]
    ahead = meta["helper_time"]
    danger = np.minimum(meta["danger_time"], harm[r, b])
    meta["danger_time"] = danger
    first = (ahead < danger) & (ahead < dt) & (ahead <= 32)
    other = (danger <= ahead) & (danger < dt) & (danger <= 32)
    stopped = np.minimum(np.minimum(ahead, danger), dt) <= 16
    y = np.c_[first & (ahead >= 24), other & (danger > 16), first, stopped][use].astype(float)
    assert not ((y[:, 0] > 0) & (y[:, 3] > 0)).any()
    silent = (clocks["shot"] > 16) & ~(
        (
            (support["shot"] <= 16) & (np.arange(10) // 5 == z["b"][r, None] // 5) & (np.arange(10) != z["b"][r, None])
        ).any(1)
    )
    groups = dict(
        all=np.ones(len(y), bool),
        first=sets["first"][use],
        silent=silent[use],
        closed=meta["closed"][use],
        multiple=sets["multiple_helpers"][use],
    )
    sub = frame.iloc[r[use]].reset_index(drop=True)
    out = []
    print("counts", len(y), y.sum(0), round(time.monotonic() - start, 1))
    compact = f.compact(projection["move"][use])
    r, b = r[use], b[use]
    meta = {key: value[use] for key, value in meta.items()}
    _, ix, demo = np.unique(sub.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    idx = r[ix]
    table, moving, braked, choice, rotated, now, after = ra.players(z, bank, events, r, b)
    valid = moving[r, choice]
    history, info = pressure(frame, z, bank, events, r, b, choice, rotated)
    exchange = info["when"] <= 16
    chosen = first[use] & (meta["chosen"] == choice)
    y = np.c_[exchange, exchange & ~info["hit"], chosen, first[use], y[:, 0], braked[r, choice]].astype(float)
    groups.update(
        hot=info["hot"],
        clear=~info["on"],
        prior=info["hit"],
        fresh=~info["hit"],
        fresh_hot=info["hot"] & ~info["hit"],
        alternatives=info["available"],
        moving=valid,
    )
    assert all(mask.dtype == bool for mask in groups.values())
    base = np.c_[table[r, choice], compact, focal(z, bank, r, b, choice)]
    tables = {"base": base, "compact": compact}
    for key, extra in history.items():
        tables[key] = np.c_[base, extra]
    arrays = {name: bu.shared({"inputs": tbl}, np.empty((len(y), 0)))[0] for name, tbl in tables.items()}
    for split, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        plan = cv[0][:, idx], cv[1][:, idx]
        assert np.array_equal(plan[1][:, demo], cv[1][:, r])
        raw = {name: estimate(x, y, demo, plan, valid) for name, x in arrays.items()}
        adjust(raw)
        compare(out, sub, y, split, raw, groups, valid)
        print(
            split,
            round(time.monotonic() - start, 1),
            {k: round(float(((val[:, 0] - y[:, 0]) ** 2).mean()), 7) for k, val in raw.items() if k in arrays},
        )
        if split == "strict":
            audit(out, sub, z, r, b, choice, y, raw, groups, meta, info, valid, now, after)
    result = pd.DataFrame(out)
    assert not result.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
    result.to_csv(dest, index=False, float_format="%.9f")
    print(len(result), round(time.monotonic() - start, 1))


def study(*pack):
    for dest in (FILE, REPORT):
        evaluate(pack, dest)
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = q.trades()
    study(*pack, *a.scan(pack[0], pack[2]))


if __name__ == "__main__":
    main()
