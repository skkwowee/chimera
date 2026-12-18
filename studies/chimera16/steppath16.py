"""Listener path 500 ms after a hidden step vs fast movement without steps.

The listener is moving before the cue. Exclude the straddling 125 ms bin.
Use the last quarter-second to decide stop (<40 units/s mean horizontal
speed), turn (at least 45 degrees vs pre-cue quarter), or continue.
Hidden means static geometry at anchor. Reception is unobserved.
"""

import numpy as np
import pandas as pd
from fastquiet16 import OUT, observations
from scipy.spatial import cKDTree


def paths():
    f = observations()
    r, i = np.divmod(f.event.to_numpy(), 10)
    pos = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, :, i, :2]
    vec = np.diff(pos, axis=1) * 8
    speed = np.linalg.norm(vec, axis=2)

    def turn(v, w):
        dot = (v * w).sum(1)
        norm = np.linalg.norm(v, axis=1) * np.linalg.norm(w, axis=1)
        return np.rad2deg(np.arccos(np.clip(dot / norm.clip(min=1), -1, 1)))

    initial = vec[:, 5:7].mean(1)
    f["entry"] = np.linalg.norm(initial, axis=1)
    f["trend"] = speed[:, 6] - speed[:, 5]
    f["curve"] = turn(vec[:, 5], vec[:, 6])
    f["prior_turn"] = (turn(vec[:, 3:5].mean(1), initial) >= 45) & (f.early >= 40)
    for end in [10, 12]:
        suffix = str((end - 8) * 125)
        final = vec[:, end - 2 : end].mean(1)
        after = speed[:, end - 2 : end].mean(1)
        change = turn(initial, final)
        stopped = after < 40
        f["stop" + suffix] = stopped
        f["turn" + suffix] = ~stopped & (change >= 45)
        f["continue" + suffix] = ~stopped & (change < 45)
        f["reverse" + suffix] = ~stopped & (change >= 135)
        f["speed" + suffix] = after
    # A listener may have several candidates. Exclude silent comparisons
    # at the same cutoff as any eligible hidden step for this listener.
    contaminated = f.event.isin(f.event[f.step])
    return f[(f.entry >= 80) & (f.step | ~contaminated)]


def match(g, strict):
    limits = dict(
        distance=240, angle=25, old=75, recent=60, current=45, early=65, entry=50, before=20, trend=80, curve=45
    )
    if strict:
        limits.update(old=40, recent=25, current=12)
    a, b = g[g.step], g[~g.step]
    x, y = [z[list(limits)].to_numpy() / list(limits.values()) for z in (a, b)]
    pairs = cKDTree(x).sparse_distance_matrix(cKDTree(y), 1, p=np.inf, output_type="ndarray")
    i, j = pairs["i"], pairs["j"]
    ok = (a.series.to_numpy()[i] != b.series.to_numpy()[j]) & (a.side.to_numpy()[i] == b.side.to_numpy()[j])
    ok &= a.prior_turn.to_numpy()[i] == b.prior_turn.to_numpy()[j]
    i, j = i[ok], j[ok]
    left, right = a.event.to_numpy(), b.event.to_numpy()
    used, take = set(), []
    for k in np.argsort(np.square(x[i] - y[j]).sum(1)):
        u, v = left[i[k]], right[j[k]]
        if u not in used and v not in used:
            used.update((u, v))
            take.append(k)
    return a.iloc[i[take]], b.iloc[j[take]]


def main():
    f = paths()
    rows = []
    for name, g in dict(
        all=f,
        strict=f,
        strict_scored=f[f.scored],
        strict_extra=f[~f.scored],
        scored=f[f.scored],
        extra=f[~f.scored],
        stable=f[f.stable],
        fresh=f[f.fresh],
        straight=f[f.curve < 20],
    ).items():
        a, b = match(g, name.startswith("strict"))
        for span in ["250", "500"]:
            result = dict(group=name, span_ms=int(span), pairs=len(a), series=len(set(a.series) | set(b.series)))
            for k in ["stop", "turn", "continue", "reverse", "speed"]:
                key = k + span
                result["step_" + k] = a[key].mean()
                result["silent_" + k] = b[key].mean()
                result[k + "_diff"] = a[key].mean() - b[key].mean()
                # Approximate series-cluster SE conditional on fixed matches.
                influence = pd.concat([a[key] - a[key].mean(), b[key].mean() - b[key]])
                cluster = influence.groupby(pd.concat([a.series, b.series])).sum()
                result[k + "_se"] = np.linalg.norm(cluster) / len(a)
            for k in ["entry", "trend", "curve", "prior_turn", "current", "angle", "distance", "before"]:
                result["step_" + k] = a[k].mean()
                result["silent_" + k] = b[k].mean()
            rows.append(result)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "steppath.csv", index=False)
    print(out.iloc[:, :20].round(3).to_string(index=False))
    print(out.iloc[:4, 24:].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
