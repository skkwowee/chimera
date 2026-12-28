"""Flash reporting and trade readiness at +32, initially blocked candidates. Development only."""

import numpy as np
import pandas as pd
from worldopenrisk16 import OUT, cohort, degrees, design, fit
from worldopenvalue16 import trades


def history(f):
    times = np.array([-16, 0, 8, 16, 24, 32])
    positive = f[:, -1] > 0
    changed = (f[:, 1:] > 0) & (f[:, 1:] != f[:, :-1])
    idx = (changed * np.arange(1, len(times))).max(1)
    unknown = positive & (idx == 0)
    onset = (times[idx] + times[np.maximum(0, idx - 1)]) / 2
    elapsed = (32 - onset) / 64
    return np.maximum(0, f[:, -1] - elapsed), unknown


def fire(d):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    emitted = np.zeros((len(d), 10, 2), bool)
    for n, (r, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, tick, src, _, gun, kind, _ = log[lo:hi].T
        dt = tick - t
        take = (kind == 2) & (gun == 1) & (dt > 0) & (dt <= 32) & (src >= 0) & (src < 10)
        emitted[n, src[take], (dt[take] > 16).astype(int)] = True
    return emitted


def main(*, extension=None, output="worldflashready16"):
    d, x, k, age, stop, u, i, j, _, first = cohort(poses=True)
    trade = trades(d, k, stop, u, i)
    keep = stop[u] > 32
    y = trade[keep]
    assert y.sum() == 188
    take, g = np.unique(u[keep], return_inverse=True)
    a = i[keep]
    b = j[keep]
    frame = d.iloc[take].reset_index(drop=True)
    now = x[take, 5]
    _, _, _, fresh = design(frame, x[take, 3], now, k[take], age[take] + 32, candidates=(g, a))
    base = fresh["base"]
    clear = (base[:, -1] > 0) & (base[:, 4] == 0)
    f = x[u[keep], :, a, 14]
    raw = f[:, -1]
    remain, unknown = history(f)
    flagged = clear & (raw >= 0.1)
    focus = flagged & (first[keep] > 32)
    assert focus.sum() == 70 and y[focus].sum() == 15
    emit = fire(frame)
    firing = emit[g, a, 1]
    aim = base[:, 2]
    oldaim = np.exp(-degrees(x[take, 1])[g, a, b] / 16)
    aligned = aim >= np.exp(-10 / 16)
    groups = dict(
        all=np.ones(len(y), bool),
        clear=clear,
        flagged=flagged,
        focus=focus,
        short=flagged & (remain < 0.1),
        long=flagged & (remain >= 0.1),
        unknown=flagged & unknown,
        aimed=flagged & aligned,
        wide=flagged & ~aligned,
        firing=flagged & firing,
        quiet=flagged & ~firing,
    )
    # Hold the same motion probes and ungated crosshair error in every comparison.
    common = np.delete(fresh["motion"], [5, base.shape[1] - 1], axis=1)

    def gate(z, mask):
        return np.c_[z, mask, mask * aim]

    hard = gate(common, clear & (raw < 0.1))
    openray = gate(common, clear)
    duration = np.c_[openray, raw.clip(0, 3), flagged, flagged * aim]
    timed = np.c_[duration, remain.clip(0, 3), unknown, flagged * remain.clip(0, 3) * aim]
    cues = np.c_[oldaim, emit[g, a], emit[g, b], firing * aim]
    bank = dict(
        hard=hard,
        open=openray,
        duration=duration,
        timed=timed,
        hard_cues=np.c_[hard, cues],
        timed_cues=np.c_[timed, cues],
        interaction=np.c_[timed, cues, flagged * oldaim, flagged * firing],
    )
    refs = dict(timed="duration", timed_cues="hard_cues", interaction="timed_cues")
    if extension is not None:
        bank, groups, refs = extension(frame, now, g, a, b, hard, emit, clear, aligned)
    rows = []
    series = frame.series.to_numpy()[g]
    cluster = np.unique(series, return_inverse=True)[1]
    for split, fold in [
        ("series", cluster % 5),
        ("maps", np.unique(frame["map"].to_numpy()[g], return_inverse=True)[1]),
    ]:
        pred = {name: fit(z, y, fold, series) for name, z in bank.items()}
        for group, mask in groups.items():
            if not mask.any():
                continue
            ids = np.unique(series[mask], return_inverse=True)[1]
            counts = np.bincount(ids)
            draws = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
            for name, p in pred.items():
                ref = refs.get(name, "hard")
                err = (p - y) ** 2
                diff = (err - (pred[ref] - y) ** 2)[mask]
                sums = np.bincount(ids, weights=diff)
                lo, hi = np.quantile(sums[draws].sum(1) / counts[draws].sum(1), [0.025, 0.975])
                call = mask & (p >= 0.25)
                rows.append(
                    dict(
                        split=split,
                        group=group,
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        series=len(counts),
                        events=y[mask].sum(),
                        expected=p[mask].sum(),
                        brier=err[mask].mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        calls=call.sum(),
                        false=(call & ~y).sum(),
                        quarter=(call & y & (stop[u[keep]] >= 48)).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / f"{output}_scores.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
