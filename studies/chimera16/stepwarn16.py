"""Recent shooter footsteps and yaw change around a fresh blocked firing bin.

Use the exact shotorient blocked subset. Exclude all step events in the
firing bin. Only the last step per half-second has a stored position.
Potential range uses the recorded radius and interpolated listener pose.
"""

import numpy as np
import pandas as pd
from shotorient16 import OUT, events


def observations(d, h):
    f = events(h, len(d))
    ok = f.enemy & f.blocked & ~(f.visible | f.hurt | f.dealt | f.shot)
    f = f[ok].copy().reset_index(drop=True)
    assert len(f) == 4975
    r, i, j, b = f[["window", "slot", "source", "bin"]].to_numpy().T
    f["series"] = d.series.to_numpy()[r]
    f["demo"] = d.demo.to_numpy()[r]
    f["round"] = d["round"].to_numpy()[r]
    f["side"] = i // 5
    # fire starts at history boundary 12+b; sound covers bins 8..15.
    t = 12 + b
    step = np.load(OUT / "demosound-local.npz")
    assert step["available"][r].all()
    sound = step["events"][: len(d), :, :, 1]
    for offset in [1, 2]:
        s = sound[r, t - 8 - offset, j]
        lag = s[:, 1, None] / 32
        listener = h[r, t - offset, i, :3] * lag + h[r, t - offset + 1, i, :3] * (1 - lag)
        f[f"step{offset}"] = s[:, 0] > 0
        f[f"reach{offset}"] = (s[:, 0] > 0) & (np.linalg.norm(listener - s[:, 3:], axis=1) <= s[:, 2])
    f["pace"] = np.linalg.norm(h[r, t, j, :2] - h[r, t - 1, j, :2], axis=1) * 2
    f["move"] = np.linalg.norm(h[r, t, i, :2] - h[r, t - 1, i, :2], axis=1) * 2
    f["gain"] = f.post - f.prior
    f["net"] = f.post + f.during
    f["turn15"] = (f.post >= 15).astype(float)
    f["end_error"] = f.initial - f.during
    return f


def match(g, strict):
    pairs = []
    for _, f in g.groupby(["series", "demo", "side"]):
        a, b = f[f.warn], f[~f.step]
        if a.empty or b.empty:
            continue

        def diff(name, a=a, b=b):
            return abs(a[name].to_numpy()[:, None] - b[name].to_numpy())

        valid = (diff("round") > 0) & (diff("distance") <= 200) & (diff("initial") <= 25)
        cost = diff("distance") / 200 + diff("initial") / 25 + diff("move") / 150 + diff("bin") / 2
        if strict:
            valid &= (diff("pace") <= 80) & (diff("move") <= 80)
            cost += diff("pace") / 80
        u, v = np.where(valid)
        used = set()
        for k in np.argsort(cost[u, v]):
            x, y = a.index[u[k]], b.index[v[k]]
            if x not in used and y not in used:
                pairs.append((x, y))
                used.update([x, y])
    return np.array(pairs, dtype=int).reshape(-1, 2).T


def main():
    d = pd.read_csv(OUT.parent / "chimera12/rows.csv")
    h = np.load(OUT.parent / "chimera12/history.npy", mmap_mode="r")
    f = observations(d, h)
    rows = []

    def report(g, seconds, scope, name):
        if g.empty:
            return
        stats = g.groupby("series").gain.agg(["sum", "size"]).to_numpy()
        ids = np.random.default_rng(16).integers(len(stats), size=(2000, len(stats)))
        num, den = stats[ids].sum(1).T
        lower, upper = np.quantile(num / den, [0.025, 0.975])
        rows.append(
            dict(
                seconds=seconds,
                scope=scope,
                group=name,
                links=len(g),
                windows=g.window.nunique(),
                series=len(stats),
                positive=(stats[:, 0] > 0).sum(),
                lower=lower,
                upper=upper,
                **g[columns].mean().to_dict(),
            )
        )

    columns = ["distance", "initial", "pace", "move", "prior", "during", "end_error", "post", "gain", "net", "turn15"]
    for seconds in [0.5, 1.0]:
        f["step"] = f.step1 if seconds == 0.5 else f.step1 | f.step2
        f["warn"] = f.reach1 if seconds == 0.5 else f.reach1 | f.reach2
        for scope, region in dict(all=f.distance > 0, near=f.distance <= 1000, far=f.distance > 1000).items():
            g = f[region]
            for name, mask in dict(in_range=g.warn, no_step=~g.step, outside=g.step & ~g.warn).items():
                report(g[mask], seconds, scope, name)
            if scope == "far":
                continue
            for strict, tag in [(False, "matched"), (True, "motion")]:
                i, j = match(g, strict)
                a, b = g.loc[i].reset_index(drop=True), g.loc[j].reset_index(drop=True)
                assert (a.series == b.series).all()
                delta = a.copy()
                delta[columns] = a[columns] - b[columns]
                for name, sub in [("warn", a), ("no_step", b), ("difference", delta)]:
                    report(sub, seconds, scope, tag + "_" + name)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stepwarn.csv", index=False)
    print(out[(out.scope == "near") & (out.seconds == 1)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
