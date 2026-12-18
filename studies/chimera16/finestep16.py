"""Development yaw time course to an opposing step source blocked at onset.

Use the actual onset position and keep target bearing fixed. Exact pulse
poses at -500, 0, 250 and 500 ms; other samples interpolate wrapped 8 Hz
yaw. Compare with a different living enemy without a step in the onset bin.
Hearing, deliberate response and visibility between samples are unknown.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def wrap(v):
    return (v + 180) % 360 - 180


def traces(d):
    n = len(d)
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")[:n]
    core = np.load(OUT / "pulsefeatures-local.npz")["core"][:n, :, :6]
    step = np.load(OUT / "demosound-local.npz")["events"][:n, :, :, 1, 0]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n]
    view = np.load(OUT / "pastview-local.npz")["possible"][:n, -5:]
    parts = []
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as data:
            onset, pose = data["onset"], data["pose"]
        a, e = np.where(core[ix, :, 2] > 0)
        i = e // 5
        j = (1 - i // 5) * 5 + e % 5
        lag = onset[a, j, 0].astype(int)
        np.testing.assert_array_equal(lag, core[ix[a], e, 4] * 128)
        keep = lag <= 96
        a, i, j, lag = [v[keep] for v in (a, i, j, lag)]
        r = ix[a]
        x = pose[a, j, :, i]
        y = pose[a, j, :, j]
        assert ((lag >= 33) & (lag <= 96)).all()
        tick = 128 - lag[:, None] + np.arange(-32, 33, 8)
        frame = tick // 8
        frac = tick % 8 / 8
        left = fine[r[:, None], frame, i[:, None]]
        right = fine[r[:, None], (frame + 1).clip(max=16), i[:, None]]
        yaw = left[..., 3] + frac * wrap(right[..., 3] - left[..., 3])
        aligned = lag % 8 == 0
        anchors = [0, 4, 6, 8]
        assert (abs(wrap(yaw[aligned][:, anchors] - x[aligned, :, 4])) < 0.01).all()
        fitted = yaw.copy()
        yaw[:, anchors] = x[:, :, 4]
        source = onset[a, j, 2:] - x[:, 1, 1:4]
        bearing = np.rad2deg(np.arctan2(source[:, 1], source[:, 0]))
        smooth = abs(wrap(fitted - bearing[:, None]))
        error = abs(wrap(yaw - bearing[:, None]))
        dist = np.linalg.norm(source, axis=1)
        assert (dist <= onset[a, j, 1]).all()
        # Compare initial geometry to another enemy at that same onset.
        choices = j[:, None] // 5 * 5 + np.arange(5)
        alt = pose[a[:, None], j[:, None], 1, choices]
        other = alt[..., 1:4] - x[:, None, 1, 1:4]
        theta = np.rad2deg(np.arctan2(other[..., 1], other[..., 0]))
        gap = abs(abs(wrap(theta - yaw[:, 4, None])) - error[:, 4, None])
        ratio = abs(np.log(np.linalg.norm(other, axis=2).clip(min=1) / dist[:, None].clip(min=1)))
        eligible = (
            (alt[..., 0] > 0) & (choices != j[:, None]) & (step[r[:, None], 7 - lag[:, None] // 32, choices] == 0)
        )
        eligible &= (abs(wrap(theta - bearing[:, None])) >= 15) & (gap <= 25) & (ratio <= np.log(1.5))
        idx = np.where(eligible, gap / 25 + ratio / np.log(1.5), np.inf).argmin(1)
        control = abs(wrap(yaw - theta[np.arange(len(r)), idx, None]))
        ok = ((left[..., 5] > 0) & (right[..., 5] > 0)).all(1)
        quiet = (x[..., 0] == x[:, 1:2, 0]).all(1) & (y[..., 0] == y[:, 1:2, 0]).all(1)
        quiet &= ~view[r, :, i, j].any(1) & ~fire[r, :, i].any(1) & ~fire[r, :, j].any(1)
        parts.append(
            (
                r[ok],
                i[ok],
                j[ok],
                dist[ok],
                aligned[ok],
                quiet[ok],
                eligible.any(1)[ok],
                error[ok],
                control[ok],
                smooth[ok],
            )
        )
    return [np.concatenate(z) for z in zip(*parts, strict=True)]


def main():
    d = pd.read_csv(OUT.parent / "chimera12/rows.csv")
    r, i, j, dist, aligned, quiet, matched, real, alt, smooth = traces(d)
    rows = []
    for scope, sel in dict(
        all=dist > 0,
        near=dist <= 600,
        far=dist > 600,
        quiet=quiet,
        exact=aligned,
        ct=i >= 5,
        t=i < 5,
        matched=matched,
        quiet_matched=matched & quiet,
    ).items():
        models = {"source": real}
        if scope == "all":
            models["interpolated"] = smooth
        if "matched" in scope:
            models.update(control=alt, difference=real - alt)
        for target, arr in models.items():
            z = arr[sel]
            series = d.series.to_numpy()[r[sel]]
            for k in range(1, 5):
                # Mirrored time bins with positive values toward the onset bearing.
                pre = z[:, 4 - k] - z[:, 5 - k]
                post = z[:, 3 + k] - z[:, 4 + k]
                before = z[:, 4 - k] - z[:, 4]
                after = z[:, 4] - z[:, 4 + k]
                by = pd.Series(after - before).groupby(series).agg(["sum", "size"]).to_numpy()
                draw = np.random.default_rng(16).integers(0, len(by), size=(2000, len(by)))
                a, b = by[draw].sum(1).T
                lower, upper = np.quantile(a / b, [0.025, 0.975])
                rows.append(
                    dict(
                        scope=scope,
                        target=target,
                        end_ms=k * 125,
                        links=len(z),
                        events=len(np.unique(10 * r[sel] + j[sel])),
                        series=len(by),
                        pre_bin=pre.mean(),
                        post_bin=post.mean(),
                        prior=before.mean(),
                        after=after.mean(),
                        change=(after - before).mean(),
                        positive=(by[:, 0] > 0).sum(),
                        lower=lower,
                        upper=upper,
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "finestep.csv", index=False)
    print(
        table[(table.scope.isin(["all", "quiet", "exact"])) | (table.target == "difference")]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
