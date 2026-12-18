"""Retrospective responses around defusing flags, including short releases."""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts
from sight16 import TriangleMesh, clear, rtcore_scene


def episodes(x, e, scene):
    live = x[:, :, 0] > 0
    flag = (x[:, :, 1] > 0) & live
    for left, j in zip(*np.where(flag[1:, 5:] & ~flag[:-1, 5:]), strict=True):
        t = left + 1
        j += 5
        ts = live[t, :5]
        end = t
        while end < len(x) and flag[end, j]:
            end += 1
        release = end < len(x) and live[end, j] and not e[t : end + 1, j, 2].any()
        early = release and end - t <= 32
        row = dict(
            alive=ts.any(),
            early=early,
            release=release,
            short=end - t <= 32,
            complete=e[t : end + 1, j, 2].any(),
            start_event=e[t, j, 0],
            nonstep=e[t, j, 3],
            step=e[t, j, 6],
            before=e[max(0, t - 32) : t, j, 6].any(),
            after=e[t + 1 : t + 33, j, 6].any(),
            after_other=e[t + 1 : t + 33, j, 3].any(),
        )
        yield "onset", row
        if not ts.any() or t < 32:
            continue
        for key, cut in [("start", t), ("half", t + 32), ("release", end + 32)]:
            if key == "release" and not early:
                continue
            if cut + 64 >= len(x) or not live[cut, j] or not live[cut, :5].any():
                continue
            if key == "release" and flag[end : cut + 1, j].any():
                continue
            others = np.arange(5, 10) != j
            start = cut - 31
            prior = e[cut - 31 : cut + 1, :5, 4].any()
            shots = e[cut + 1 : cut + 65, :5, 4]
            toward = x[cut + 1 : cut + 65, :5]
            delta = x[cut, j, 2:5] - toward[:, :, 2:5]
            yaw, pitch = np.deg2rad(toward[:, :, 5:7]).transpose(2, 0, 1)
            aim = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
            aligned = (delta * aim).sum(2) > np.linalg.norm(delta, axis=2) * np.cos(np.deg2rad(15))
            tick, attacker = np.where(live[cut : cut + 65, :5] & live[cut : cut + 65, j, None])
            a = x[tick + cut, attacker]
            b = x[tick + cut, j]
            eye = a[:, 2:5].copy()
            eye[:, 2] += 64 - 18 * a[:, 7]
            body = b[:, 2:5].copy()
            body[:, 2] += 45 - 14 * b[:, 7]
            line = clear(scene, eye, body)
            if key == "start" and cut >= 64 and live[cut, :5].sum() == 1 and not line[tick == 0].any():
                a = np.flatnonzero(live[cut, :5])[0]
                old = x[cut - 64 : cut, a]
                target = x[cut - 64 : cut, j]
                prev = old[:, 2:5].copy()
                prev[:, 2] += 64 - 18 * old[:, 7]
                dest = target[:, 2:5].copy()
                dest[:, 2] += 45 - 14 * target[:, 7]
                yield (
                    "lone",
                    dict(
                        one=live[cut, 5:].sum() == 1,
                        prior_clear=clear(scene, prev, dest).any(),
                        later_clear=line[tick > 0].any(),
                        prior_fire=e[cut - 64 : cut, a, 4].any(),
                        fire=shots.any(),
                        aimed=(shots & aligned).any(),
                        prior_step=e[cut - 32 : cut, j, 6].any(),
                    ),
                )
            yield (
                key,
                dict(
                    step=e[start : cut + 1, j, 6].any(),
                    other=e[start : cut + 1, 5:, 6][:, others].any(),
                    prior_step=e[max(0, t - 32) : t, j, 6].any(),
                    holding=flag[cut, j],
                    blocked=not line[tick == 0].any(),
                    later_clear=line[tick > 0].any(),
                    prior_fire=prior,
                    fire=shots.any(),
                    aimed=(shots & aligned).any(),
                    defender_fire=e[start : cut + 1, j, 4].any(),
                    one=live[cut, :5].sum() == 1 and live[cut, 5:].sum() == 1,
                    dead=not live[cut + 64, j],
                ),
            )


def main():
    dev = load_forecasts()[0]
    h = development()[1]
    flags = np.load(OUT / "defuseticks-local.npy", mmap_mode="r")
    observed = np.load(DEST / "observed_local.npy", mmap_mode="r")
    totals = []
    records = []
    checks = 0
    last = None
    for (name, series, demo), idx in dev.groupby(["map", "series", "demo"]).indices.items():
        if last != name:
            tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            _mesh = TriangleMesh(scene, tri)
            last = name
        key = f"{series}_{demo}"
        cache = np.load(OUT / "tapclock_v2_local" / (key + ".npz"))
        if not len(cache["spans"]):
            continue
        totals.append(cache["totals"])
        times = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
        for k, start, end in cache["spans"]:
            x = cache[f"x{k}"]
            e = cache[f"e{k}"]
            assert len(x) == end - start + 1
            for i in idx[dev.iloc[idx]["round"].to_numpy() == k]:
                cut = int(times[k - 1, 0] + dev.seconds.iloc[i] * 64 - start)
                if cut < 0:
                    continue
                np.testing.assert_array_equal(x[cut, :, 0], h[i, -1, :, 5])
                active = (x[:, 5:, 1] > 0) & (x[:, 5:, 0] > 0)
                np.testing.assert_array_equal(active[cut], observed[i, -1, 5:, 3] > 0)
                m = min(320, len(x) - cut - 1)
                np.testing.assert_array_equal(active[cut + 1 : cut + m + 1], flags[i, :m])
                checks += 1
            gaps = np.flatnonzero((x == 0).all((1, 2)))
            assert ((gaps > 0) & (gaps < len(x) - 1)).all() and (np.diff(gaps) > 1).all()
            # Carry pose across isolated missing ticks. Bridge only uninterrupted flags.
            x[gaps] = x[gaps - 1]
            x[gaps, :, 1] *= x[gaps + 1, :, 1]
            for kind, row in episodes(x, e, scene):
                records.append(dict(series=series, demo=demo, round=k, kind=kind, **row))
    assert checks == 1692, checks
    totals = np.array(totals)
    pd.DataFrame(
        dict(
            event=["begin", "abort", "defused", "sound", "fire", "reload"],
            files=(totals > 0).sum(0),
            total=totals.sum(0),
        )
    ).to_csv(OUT / "tapevents.csv", index=False)
    df = pd.DataFrame(records)
    rows = []
    for kind, g in df.groupby("kind"):
        keys = (
            ["alive", "early", "release"]
            if kind == "onset"
            else ["step", "prior_step", "other", "holding", "one", "blocked"]
        )
        if kind == "lone":
            keys = ["one", "prior_step"]
        for field in ["all", *keys]:
            for v in [True] if field == "all" else [True, False]:
                part = g if field == "all" else g[g[field] == v]
                if not len(part):
                    continue
                vals = (
                    part.drop(columns=["series", "demo", "round", "kind"]).dropna(axis=1, how="all").astype(int).sum()
                )
                rows.append(
                    dict(
                        anchor=kind,
                        field=field,
                        yes=v,
                        events=len(part),
                        rounds=part.groupby(["series", "demo", "round"]).ngroups,
                        series=part.series.nunique(),
                        **vals.to_dict(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "tapreply.csv", index=False)


if __name__ == "__main__":
    main()
