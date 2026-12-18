"""Retrospective CT response to a dropped carrier versus another attacker dying.

Positions use the last live half-second sample. Compare one second before
and one second after the death bin, excluding that bin. Only scored
development windows are used. Outcomes identify events, not predictors.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def events(d, h):
    live = h[..., 5] > 0
    r, t, v = np.where(live[:, :-1, :5] & ~live[:, 1:, :5])
    half = d.seconds.to_numpy()[r] * 2 + t - 16
    keep = (t >= 2) & (t <= 13) & (half >= 20) & (h[r, t, 0, 13] == 0)
    r, t, v, half = [a[keep] for a in (r, t, v, half)]
    keys = ["series", "demo", "round", "seconds"]
    # Link to the preceding five-second cutoff to identify tick and killer.
    prior = d.set_index(keys).index.get_indexer(d.iloc[r].assign(seconds=(half // 10) * 5).set_index(keys).index)
    assert (prior >= 0).all()
    data = np.load(OUT / "outcomes-local.npz")
    death = data["when"][prior, v] + 64 * d.seconds.to_numpy()[prior]
    killer = data["who"][prior, v]
    assert ((death > half * 32) & (death <= (half + 1) * 32)).all()
    names = d.series.astype(str) + "_" + d.demo
    drops = set()
    for name in names.unique():
        a = np.load(OUT / "forkdrops_local" / (name + ".npy"))
        drops.update((name, k, tick, who) for k, tick, who, same, *_ in a if same)
    ids = list(zip(names.to_numpy()[r], d["round"].to_numpy()[r], death, v, strict=True))
    unique = ~pd.MultiIndex.from_tuples(ids).duplicated()
    confirmed = np.array([key in drops for key in ids])
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    holder = inv[r, t, v, 0] > 0
    ok = unique & (killer >= 5) & (confirmed == holder) & (inv[r, t, :5, 0].sum(1) == 1)
    print("Deaths, confirmed carriers", ok.sum(), (ok & holder).sum())
    r, t, v, half, killer, holder = [a[ok] for a in (r, t, v, half, killer, holder)]
    e, ct = np.where(live[r, t + 3, 5:])
    ct += 5
    r, t, v = r[e], t[e], v[e]
    x = h[r[:, None], t[:, None] + [-2, 0, 1, 3], ct[:, None]].astype(float)
    assert (x[..., 5] > 0).all()
    victim = h[r, t, v]
    delta = victim[:, None, :3] - x[..., :3]
    dist = np.linalg.norm(delta, axis=2)
    delta[..., 2] += 45 - 14 * victim[:, None, 11] - (64 - 18 * x[..., 11])
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    view = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    bearing = delta[:, 1] / np.linalg.norm(delta[:, 1], axis=1, keepdims=True).clip(min=1e-6)
    err = np.rad2deg(np.arccos((view * bearing[:, None]).sum(2).clip(-1, 1)))
    frame = d.iloc[r][["series", "demo", "round"]].reset_index(drop=True)
    frame["event"] = e
    frame["carrier"] = holder[e]
    frame["observer"] = ct != killer[e]
    frame["distance"] = dist[:, 1]
    frame["angle"] = err[:, 1]
    frame["clock"] = half[e] / 2
    frame["count"] = live[r, t, :5].sum(1)
    frame["defenders"] = live[r, t, 5:].sum(1)
    for metric, z in [("approach", dist), ("turn", err)]:
        frame[metric + "_before"] = z[:, 0] - z[:, 1]
        frame[metric + "_after"] = z[:, 2] - z[:, 3]
        frame[metric + "_bin"] = z[:, 1] - z[:, 2]
    return frame


def match(frame, strict):
    # One-to-one CT observations, without replacement. Keep killer role fixed.
    pairs = []
    for _, g in frame.groupby(["series", "demo", "observer"]):
        a = g[g.carrier]
        b = g[~g.carrier]

        def gap(field, a=a, b=b):
            return np.abs(a[field].to_numpy()[:, None] - b[field].to_numpy())

        ratio = gap("distance") / np.minimum.outer(a.distance.to_numpy(), b.distance.to_numpy()).clip(min=1)
        angle = gap("angle")
        clock = gap("clock")
        count = gap("count")
        defenders = gap("defenders")
        ok = (ratio <= 0.25) & (angle <= 15) & (gap("round") > 0)
        if strict:
            ok &= (clock <= 30) & (count <= 1) & (defenders <= 1)
        i, j = np.where(ok)
        cost = ratio * 4 + angle / 15 + clock / 90 + (count + defenders) / 5
        used = set()
        for p in np.argsort(cost[i, j], kind="stable"):
            x, y = a.index[i[p]], b.index[j[p]]
            if x not in used and y not in used:
                pairs.append((x, y))
                used.update([x, y])
    u, v = np.array(pairs).T
    return frame.loc[u].reset_index(drop=True), frame.loc[v].reset_index(drop=True)


def main():
    root = OUT.parent / "chimera12"
    d = pd.read_csv(root / "rows.csv")
    h = np.load(root / "history.npy", mmap_mode="r")
    frame = events(d, h)
    rows = []
    for strict in (False, True):
        x, y = match(frame, strict)
        for role, mask in [
            ("other_ct", x.observer),
            ("killer", ~x.observer),
            ("other_ct_near", x.observer & (x.distance <= 1000) & (y.distance <= 1000)),
            ("other_ct_far", x.observer & (x.distance > 1000) & (y.distance > 1000)),
        ]:
            a, b = x[mask], y[mask]
            if not len(a):
                continue
            for metric in ["approach", "turn"]:
                before, after, event = [metric + s for s in ("_before", "_after", "_bin")]
                change = a[after] - b[after] - (a[before] - b[before])
                series = change.groupby(a.series).mean()
                rng = np.random.default_rng(16)
                samples = rng.choice(series.to_numpy(), size=(10000, len(series))).mean(1)
                lower, upper = np.quantile(samples, [0.025, 0.975])
                rows.append(
                    dict(
                        strict=strict,
                        role=role,
                        metric=metric,
                        pairs=len(a),
                        carrier_deaths=a.event.nunique(),
                        control_deaths=b.event.nunique(),
                        carrier_distance=a.distance.mean(),
                        control_distance=b.distance.mean(),
                        carrier_error=a.angle.mean(),
                        control_error=b.angle.mean(),
                        carrier_before=a[before].mean(),
                        control_before=b[before].mean(),
                        carrier_bin=a[event].mean(),
                        control_bin=b[event].mean(),
                        carrier_after=a[after].mean(),
                        control_after=b[after].mean(),
                        paired_change=change.mean(),
                        series_change=series.mean(),
                        series_lower=lower,
                        series_upper=upper,
                        positive=(series > 0).sum(),
                        series=len(series),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "groundturn.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
