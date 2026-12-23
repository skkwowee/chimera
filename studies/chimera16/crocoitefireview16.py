"""Crocoite. Do competing fights predict fresh exchanges or ongoing hits?

Development spectator replay. Keep Crocoite quiet blocked trade queries
and the projected helper. Fresh excludes any firearm damage either way
in the prior second including the current tick between that helper and
any enemy except the focal rival, even an enemy since eliminated.
Cold additionally excludes a shot within 16 ticks by either side of a
currently aligned competing edge. No line requires no current alignment
within five degrees through static geometry. No subset implies a player
heard, saw or intended anything. First per round is selected by time
then original row order independently of outcomes.

Refit inside each main cohort. Fit separate early (+1 to +16) and late
(+17 to +32, no earlier exchange) first firearm damage, selected helper
arrival ahead of other events within +32 and trader-side win. Include
round endings and deaths without the event as negatives. Compare base
movement, weapon, HP and rival context, competing sight lines, shot and
injury cues, wrong live helper, earlier state and changes to individual
sight lines over 125 ms. Series intervals condition on fitted predictions.
One first threshold crossing per eligible round, highest prediction at
ties. Run twice on a shared development scan.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from crocoiteview16 import a, ar, bu, c, f, focal, k, m, p, pressure, q, ra, s, v

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-crocoitefireview.csv"
REPORT = q.OUT / "crocoitefireview.csv"
TASKS = ("quick", "late", "arrive", "win")


def contacts(z, events, r, b, h):
    ids, ev = c.window(events, z["r"][r], z["t"][r] - 64, 96)
    _, tick, src, dst, gun, kind, hp = ev.T
    dt = tick - z["t"][r[ids]]
    opponent = np.where(src == h[ids], dst, src)
    edge = ((src == h[ids]) | (dst == h[ids])) & (opponent != b[ids])
    gunhit = edge & (kind == 0) & (gun == 1) & (hp > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    history = np.zeros(len(r), bool)
    history[ids[gunhit & (dt <= 0)]] = True
    later = gunhit & (dt > 0) & (tick < z["end"][r[ids]])
    first = np.full(len(r), 999)
    np.minimum.at(first, ids[later], dt[later])
    trace = np.full((len(r), 3), -1)
    pick = later & (dt == first[ids])
    trace[ids[pick]] = np.c_[src[pick], dst[pick], hp[pick]]
    return history, first, trace


def changes(frame, z, bank, r, b, helper):
    edges, poses, index, n, _ = v.matrix(frame, z, bank)
    t = index[r]
    slot = np.arange(10)
    valid = (slot != b[:, None]) & (slot // 5 != helper[:, None] // 5) & (poses[t, :, 5] > 0)
    cols = []
    for g in (edges, edges.swapaxes(1, 2)):
        now = g[t, helper]
        old = g[t - n, helper]
        for i in (0, 1, 2, 3):
            x, y = now[:, :, i], old[:, :, i]
            for val in (x - y, y - x, x * y):
                cols.append(np.where(valid, val, 0).max(1))
    return np.column_stack(cols)


def fit(table, y, demo, plan, use):
    stats = p.summarise(table, y, demo, use)
    pred = np.full_like(y, np.nan)
    for train, test in zip(*plan, strict=True):
        keep = test[demo] & use
        if keep.any():
            pred[keep] = s.transfer(table[keep], stats[train].sum(0)).clip(0, 1)
    assert np.isfinite(pred[use]).all()
    return pred


def earliest(z, r, mask, forecast):
    ids = np.flatnonzero(mask)
    ids = ids[np.lexsort((-forecast[ids], z["t"][r[ids]], z["r"][r[ids]]))]
    return ids[np.unique(z["r"][r[ids]], return_index=True)[1]]


def alerts(out, sub, z, r, b, h, scope, use, y, pred, when, trace):
    score = pred["pressure"][:, 0]
    count = len(np.unique(z["r"][r[use]]))
    for cut in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
        ids = earliest(z, r, use & (score >= cut), score)
        if len(ids) < 5:
            continue
        hits = ids[y[ids, 0] > 0]
        ci = c.intervals(sub.iloc[ids], np.ones(len(ids)), y[ids, :1])
        out.append(
            dict(
                split="alert",
                scope=scope,
                task="quick",
                model="pressure",
                cut=cut,
                n=len(ids),
                eligible=count,
                positive=len(hits),
                observed=len(hits) / len(ids),
                forecast=score[ids].mean(),
                series_low=ci["series_low"][0],
                series_high=ci["series_high"][0],
                lead=np.median(when[hits]) / 64 if len(hits) else None,
            )
        )
        if scope == "cold" and cut in (0.1, 0.3):
            for subset in (hits, ids[y[ids, 0] == 0]):
                if not len(subset):
                    continue
                i = subset[score[subset].argmax()]
                row = sub.iloc[i]
                print(
                    "case",
                    cut,
                    row.pair,
                    row["map"],
                    row["round"],
                    z["t"][r[i]],
                    "trader helper rival",
                    z["b"][r[i]],
                    h[i],
                    b[i],
                    "src dst hp dt",
                    trace[i],
                    when[i],
                    "base pressure",
                    pred["base"][i, 0],
                    score[i],
                )


def compare(out, sub, y, split, scope, ids, pred):
    pairs = [
        ("pressure", "base"),
        ("pressure", "wrong"),
        ("pressure", "earlier"),
        ("pressure", "geometry"),
        ("change", "pressure"),
        ("geometry", "base"),
    ]
    rows = []
    diffs = []
    for model, ref in pairs:
        for j, task in enumerate(TASKS):
            truth = y[ids, j]
            loss = (pred[model][ids, j] - truth) ** 2
            base = (pred[ref][ids, j] - truth) ** 2
            diffs.append(base - loss)
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    model=model,
                    ref=ref,
                    task=task,
                    n=len(ids),
                    positive=truth.sum(),
                    observed=truth.mean(),
                    forecast=pred[model][ids, j].mean(),
                    score=loss.mean(),
                    base=base.mean(),
                    gain=diffs[-1].mean(),
                )
            )
    ci = c.intervals(sub.iloc[ids], np.ones(len(ids)), np.column_stack(diffs))
    for j, row in enumerate(rows):
        out.append(dict(**row, series_low=ci["series_low"][j], series_high=ci["series_high"][j]))


def evaluate(pack, dest):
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
    first = (ahead < danger) & (ahead < dt) & (ahead <= 32)
    compact = f.compact(projection["move"][use])
    r, b = r[use], b[use]
    sub = frame.iloc[r].reset_index(drop=True)
    _, ix, demo = np.unique(sub.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    idx = r[ix]
    table, _, _, h, rotated, _, _ = ra.players(z, bank, events, r, b)
    history, info = pressure(frame, z, bank, events, r, b, h, rotated)
    active, when, trace = contacts(z, events, r, b, h)
    assert np.array_equal(info["when"], np.where(when <= 16, when, 999))
    chosen = first[use] & (meta["chosen"][use] == h)
    win = sub.win.to_numpy() == (z["b"][r] < 5)
    y = np.c_[when <= 16, (when > 16) & (when <= 32), chosen, win].astype(float)
    fresh = ~active
    cold = fresh & ~info["hot"]
    groups = dict(all=np.ones(len(y), bool), active=active, fresh=fresh, cold=cold, no_line=fresh & ~info["on"])
    base = np.c_[table[r, h], compact, focal(z, bank, r, b, h)]
    history["change"] = np.c_[history["pressure"], changes(frame, z, bank, r, b, h)]
    tables = {
        "base": base,
        **{key: np.c_[base, history[key]] for key in ("pressure", "wrong", "earlier", "geometry", "change")},
    }
    arrays = {name: bu.shared({"inputs": tbl}, np.empty((len(y), 0)))[0] for name, tbl in tables.items()}
    out = []
    for split, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        plan = cv[0][:, idx], cv[1][:, idx]
        assert np.array_equal(plan[1][:, demo], cv[1][:, r])
        for scope, mask in groups.items():
            pred = {name: fit(x, y, demo, plan, mask) for name, x in arrays.items()}
            compare(out, sub, y, split, scope, np.flatnonzero(mask), pred)
            once = earliest(z, r, mask, np.zeros(len(y)))
            compare(out, sub, y, split, scope + "_first", once, pred)
            if split == "strict":
                alerts(out, sub, z, r, b, h, scope, mask, y, pred, when, trace)
        print(split, len(out))
    pd.DataFrame(out).to_csv(dest, index=False, float_format="%.9f")


def main():
    pack = q.trades()
    sample = (*pack, *a.scan(pack[0], pack[2]))
    for dest in (FILE, REPORT):
        evaluate(sample, dest)
    assert FILE.read_bytes() == REPORT.read_bytes()
    print("verified")


if __name__ == "__main__":
    main()
