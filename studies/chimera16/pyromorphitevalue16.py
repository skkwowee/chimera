"""Pyromorphite. What happens first when a trader has a blocked rival?

On development demos follow Mimetite's overlapping live blocked pairs.
At most 32 ticks after observation, stop at the first qualifying camera
turn, opening through static geometry, either death, or round end.
Sample geometry and turns every eight ticks. Opening preempts turn
and a death at either sample takes priority. Use event ticks for deaths,
rival before trader on death ties and death before round end. Geometry
does not imply perception. Steps and shots represent demo emissions.

Compare direct 32-tick forecasts with four conditional 8-tick event
hazards. Refit at each horizon using only training cases still at risk.
All feature values stay frozen at the query, even for later forecasts.
Project ridge risks onto the simplex by proportional scaling if needed
and assign the remainder to no event. Score each binary outcome and
their summed multiclass Brier. The exposure ablation adds rival and
trader threats from all live opponents using geometry and camera angle.
Line and angle keep just incoming clear geometry or just camera alignment
through all surfaces, respectively. Trader only retains incoming threat
features for the trader, rival only those for the blocked opponent.
Wrong exposure rotates the rival among live foes, leaving the trader
unchanged. Wrong cue rotates just the signal. First is per trade-rival.

Reports use paired fixed-forecast series intervals without search or
refit uncertainty. Win is the trader's round result. Win conditional
on a realized first event is descriptive only, never a feature.
Replay-only analysis. Two complete fits share one in-memory demo scan.
"""

import filecmp
import os
import time
from pathlib import Path

import mimetitevalue16 as m
import numpy as np
import pandas as pd
from mimetitevalue16 import a, ar, bu, c, j, q, w

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-pyromorphitevalue.csv"
REPORT = q.OUT / "pyromorphitevalue.csv"
CATEGORIES = ["none", "turn", "open", "rival", "trader", "end"]


def compete(z, events, r, b, times):
    rows, log = c.window(events, z["r"], z["t"], 32)
    _, tick, src, dst, gun, kind, hp = log.T
    death = np.full_like(times["turn"], 999)
    ok = (kind == 1) & (dst >= 0)
    np.minimum.at(death, (rows[ok], dst[ok]), tick[ok] - z["t"][rows[ok]])
    potential = np.stack(
        [times["turn"][r, b], times["opening"][r, b], death[r, b], death[r, z["b"][r]], z["end"][r] - z["t"][r]], 1
    )
    dt = potential.min(1)
    cause = np.where(dt <= 32, potential.argmin(1) + 1, 0)
    assert (dt > 0).all()
    assert ((cause == 1) == (times["turn"][r, b] <= 32)).all()
    return dt, cause


def exposure(frame, z, bank):
    """Measure incoming angles for all ten players including alternate opponents."""
    pose = bank[0][z["step"], z["event"]]
    live = pose[:, :, 5] > 0
    rivals = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (rivals[:, None] != rivals)
    g = np.zeros((len(frame), 10, 10, 5), "f")
    for name, index in frame.groupby("map").indices.items():
        rr, src, dst = np.nonzero(valid[index])
        ix = index[rr]
        u, v = pose[ix, src], pose[ix, dst]
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = q.rtcore_scene.EmbreeScene()
        mesh = q.TriangleMesh(scene, tri)
        line = q.cast(scene, u, v).mean(1)
        del mesh, scene, tri
        err = j.e.angles(u, v, w.h.face(u))
        mutual = j.e.angles(v, u, w.h.face(v))
        sharp = np.exp(-err / 8)
        g[ix, src, dst] = np.c_[line, sharp, line * sharp, (line > 0) & (err < 5), line * np.exp(-mutual / 8)]
    return np.concatenate([g.max(1), g[:, :, :, 0:1].sum(1)], 2)


def summarise(x, y, group, active):
    """Fold-invariant raw first and second moments of at-risk rows by demo."""
    data = np.column_stack((np.ones(len(y)), x, y)).astype(float)
    out = np.empty((group.max() + 1, data.shape[1], data.shape[1]))
    for i in range(len(out)):
        tmp = data[(group == i) & active]
        out[i] = tmp.T @ tmp
    return out


def forecast(x, y, moments, cv, r, idx, keys):
    # Same training standardization and penalty as ar.fit.
    n = x.shape[1] + 1
    pred = {k: np.zeros_like(y, dtype=float) for k in keys}
    for train, test in zip(*cv, strict=True):
        assert not (train & test).any()
        hold = test[r]
        S = moments[train[idx]].sum(0)
        mean = S[0, 1:] / S[0, 0]
        scale = np.sqrt(np.maximum(0, np.diag(S)[1:n] / S[0, 0] - mean[: n - 1] ** 2)).clip(0.12)
        centered = (S[1:n, 1:] - np.outer(mean[: n - 1], S[0, 1:])) / scale[:, None]
        mat = centered[:, : n - 1] / scale[None, :] + 250 * np.eye(n - 1)
        target = centered[:, n - 1 :]
        holdx = (x[hold] - mean[: n - 1]) / scale
        for k, cols in keys.items():
            alpha = np.linalg.solve(mat[np.ix_(cols, cols)], target[cols])
            pred[k][hold] = (mean[n - 1 :] + holdx[:, cols] @ alpha).clip(0.005, 0.995)
    return pred


def cumulative(stages):
    accum = np.zeros_like(stages[0])
    alive = np.ones((len(accum), 1))
    for p in stages:
        hazard = p / p.sum(1, keepdims=True).clip(1)
        accum += alive * hazard
        alive *= 1 - hazard.sum(1, keepdims=True)
    return np.column_stack([alive, accum])


def forecasts(x, truth, moments, cv, r, idx, keys):
    raw = forecast(x, truth, moments[0], cv, r, idx, keys)
    result = {name: cumulative([p]) for name, p in raw.items()}
    hz_keys = {k: keys[k] for k in ["history", "cue", "threat", "combined", "wrong", "earlier"]}
    steps = [forecast(x, truth, S, cv, r, idx, hz_keys) for S in moments[1:]]
    for k in hz_keys:
        result["clock_" + k] = cumulative([stage[k] for stage in steps])
    # Only the turn hazard receives the emission signal in turn_only.
    for k in ("turn_only", "others_only"):
        sel = (np.arange(5) == 0) == (k == "turn_only")
        result[k] = cumulative([np.where(sel, h["combined"], h["threat"]) for h in steps])
    return result


def compare(out, frame, split, y, raw, groups):
    pairs = {
        "combined": [
            "history",
            "cue",
            "threat",
            "wrong",
            "earlier",
            "rotate",
            "gun",
            "step",
            "line",
            "angle",
            "trader_only",
            "rival_only",
        ],
        "cue": ["history"],
        "threat": ["history", "rotate"],
        "clock_combined": [
            "combined",
            "clock_threat",
            "clock_cue",
            "clock_history",
            "clock_earlier",
            "clock_wrong",
            "turn_only",
            "others_only",
        ],
    }
    loss = {k: (p - y) ** 2 for k, p in raw.items()}
    for name in ("all", "first", "multiple", "stable_new", "gun_only", "step_only", "quiet"):
        keep = np.flatnonzero(groups[name])
        sub = frame.iloc[keep]
        stats = []
        gains = []
        for model, refs in pairs.items():
            for ref in refs:
                if name != "all" and (model, ref) not in (
                    ("combined", "threat"),
                    ("combined", "cue"),
                    ("threat", "rotate"),
                    ("clock_combined", "combined"),
                    ("clock_combined", "clock_threat"),
                ):
                    continue
                for i, label in enumerate(CATEGORIES + ["joint"]):
                    if label == "end" or (label == "none" and name != "all"):
                        continue
                    if label == "joint":
                        cost = loss[model][keep].sum(1)
                        base = loss[ref][keep].sum(1)
                    else:
                        cost = loss[model][keep, i]
                        base = loss[ref][keep, i]
                    gains.append(base - cost)
                    stats.append(
                        dict(
                            split=split,
                            scope=name,
                            task=label,
                            model=model,
                            ref=ref,
                            n=len(keep),
                            base=base.mean(),
                            score=cost.mean(),
                            gain=gains[-1].mean(),
                        )
                    )
        band = c.intervals(sub, np.ones(len(keep)), np.column_stack(gains))
        for i, line in enumerate(stats):
            out.append(dict(**line, series_low=band["series_low"][i], series_high=band["series_high"][i]))


def outcomes(out, frame, z, r, b, dt, y, groups, raw, clocks, exposed):
    win = frame.win.to_numpy() == (z["b"][r] < 5)
    for name in ("all", "first", "gun_only", "step_only", "quiet", "new_shot", "new_step", "new_quiet", "stable_new"):
        keep = np.flatnonzero(groups[name])
        sub = frame.iloc[keep]
        diff = y[keep] - raw["threat"][keep]
        band = c.intervals(sub, np.ones(len(keep)), np.column_stack([y[keep], diff]))
        for i, label in enumerate(CATEGORIES):
            ii = keep[y[keep, i] == 1]
            out.append(
                dict(
                    split="observed",
                    scope=name,
                    task=label,
                    model="threat",
                    n=len(keep),
                    observed=y[keep, i].mean(),
                    positive=len(ii),
                    forecast=raw["threat"][keep, i].mean(),
                    cue_forecast=raw["combined"][keep, i].mean(),
                    residual=diff[:, i].mean(),
                    win=win[ii].mean() if len(ii) else None,
                    lead=np.median(dt[ii]) / 64 if len(ii) and i else None,
                    series_low=band["series_low"][i],
                    series_high=band["series_high"][i],
                    res_low=band["series_low"][i + 6],
                    res_high=band["series_high"][i + 6],
                )
            )
    for i in (1, 2, 3, 4):
        p = raw["combined"][:, i]
        for cut in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            ix = np.flatnonzero(p >= cut)
            if len(ix) < 10:
                continue
            ix = ix[np.lexsort((-p[ix], z["t"][r[ix]], z["r"][r[ix]]))]
            ix = ix[np.unique(z["r"][r[ix]], return_index=True)[1]]
            if len(ix) < 8:
                continue
            yes = ix[y[ix, i] == 1]
            band = c.intervals(frame.iloc[ix], np.ones(len(ix)), y[ix, i, None])
            out.append(
                dict(
                    split="alert",
                    scope="first",
                    task=CATEGORIES[i],
                    model="combined",
                    n=len(ix),
                    cut=cut,
                    positive=len(yes),
                    miss=len(ix) - len(yes),
                    forecast=p[ix].mean(),
                    observed=len(yes) / len(ix),
                    series_low=band["series_low"][0],
                    series_high=band["series_high"][0],
                    lead=np.median(dt[yes]) / 64 if len(yes) else None,
                )
            )
        for good in [True, False]:
            ii = np.flatnonzero(groups["gun_only"] & ((y[:, i] == 1) == good))
            if not len(ii):
                continue
            k = ii[p[ii].argmax()]
            f = frame.iloc[k]
            print(
                "case",
                CATEGORIES[i],
                good,
                f.pair,
                f["map"],
                f["round"],
                z["t"][r[k]],
                "trader foe",
                z["b"][r[k]],
                b[k],
                "shot",
                clocks["shot"][k],
                "p",
                np.round(raw["combined"][k], 3),
                "cause",
                CATEGORIES[y[k].argmax()],
                "dt",
                dt[k],
                "win",
                int(win[k]),
                "lines",
                " ".join(str(round(float(m), 2)) for m in exposed[r[k], b[k]]),
            )


def evaluate(pack, dest):
    began = time.monotonic()
    d, events = pack[:2]
    frame, z, bank, memory = m.prepare(*pack)
    _, times = m.transitions(z, events, bank)
    r, b, features, groups, clocks = m.inputs(frame, z, bank, memory, events)
    dt, cause = compete(z, events, r, b, times)
    y = np.eye(6)[cause]
    exposed = exposure(frame, z, bank)
    peer = c.rotate(z["foes"])[r, b]
    tables = {k: features[k] for k in ("history", "cue")}
    for name, key in (
        ("threat", "history"),
        ("combined", "cue"),
        ("wrong", "wrong"),
        ("earlier", "earlier"),
        ("gun", "gun"),
        ("step", "step"),
        ("rotate", "history"),
    ):
        foe = peer if name == "rotate" else b
        tables[name] = np.column_stack([features[key], exposed[r, foe], exposed[r, z["b"][r]]])
    trader = exposed[r, z["b"][r]]
    other = exposed[r, b]
    tables["trader_only"] = np.column_stack([tables["cue"], trader])
    tables["rival_only"] = np.column_stack([tables["cue"], other])
    tables["line"] = np.column_stack([tables["cue"], trader[:, [0, 5]], other[:, [0, 5]]])
    tables["angle"] = np.column_stack([tables["cue"], trader[:, 1], other[:, 1]])
    x, keys = bu.shared(tables, np.empty((len(r), 0)))
    _, idx, group = np.unique(frame.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    print("risk", x.shape, y.sum(0), round(time.monotonic() - began, 1))
    moments = [summarise(x, y[:, 1:], group[r], np.ones(len(r), bool))]
    for t in (8, 16, 24, 32):
        moments.append(summarise(x, y[:, 1:] * (dt <= t)[:, None], group[r], dt > t - 8))
    out = []
    sub = frame.iloc[r].reset_index(drop=True)
    for split, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        assert np.array_equal(cv[0][:, idx][:, group], cv[0])
        raw = forecasts(x, y[:, 1:], moments, cv, r, idx, keys)
        compare(out, sub, split, y, raw, groups)
        print(
            split,
            round(time.monotonic() - began, 1),
            {k: round(float(((p - y) ** 2).sum(1).mean()), 6) for k, p in raw.items()},
        )
        if split == "strict":
            outcomes(out, sub, z, r, b, dt, y, groups, raw, clocks, exposed)
    table = pd.DataFrame(out)
    assert not table.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
    table.to_csv(dest, index=False, float_format="%.9f")
    print(len(table), round(time.monotonic() - began, 1))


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
