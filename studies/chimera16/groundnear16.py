"""Retrospective retriever ranking, conditional on a recorded development pickup.

Link exact demo/round/drop tick and verify every future wait. Position is
the dropper's origin, not the resting bomb. A nearest-player ranking does
not predict whether a pickup happens. No models or forecast inputs saved.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def labels(d):
    z = pd.read_pickle(OUT / "groundclock-local.pkl")
    z = z[z.row < len(d)].reset_index(drop=True)
    z["wait"] = np.load(OUT / "groundwait-local.npy")[z.index]
    z["tick"] = np.rint((d.seconds.to_numpy()[z.row] - z.age) * 64).astype(int)
    for key in ["series", "demo", "round"]:
        z[key] = d[key].to_numpy()[z.row]
    names = z.series.astype(str) + "_" + z.demo
    drops = {}
    for name in names.unique():
        a = np.load(OUT / "forkdrops_local" / (name + ".npy"))
        for k, t, source, death, duration, target, tie, end in a:
            drops[name, k, t] = (source, death, duration, target, tie, end)
    keys = list(zip(names, z["round"], z.tick, strict=True))
    source, death, duration, target, tie, end = np.array([drops[key] for key in keys]).T
    assert not tie.any()
    np.testing.assert_array_equal(z.death, death)
    np.testing.assert_array_equal(z.wait, np.where(duration > 0, duration - z.age * 64, -1))
    z["target"] = target
    z["source"] = source
    z["first"] = ~pd.MultiIndex.from_tuples(keys).duplicated()
    assert (z.wait.gt(0) == (target >= 0)).all()
    return z


def scores(z, h):
    ix = z.row.to_numpy()
    g = np.load(OUT / "groundguard-local.npz")
    np.testing.assert_array_equal(ix, g["ix"][: len(ix)])
    line = g["line"][: len(ix), :, :5]
    nav = g["route"][: len(ix), :, :5]
    xyz = z[["x", "y", "z"]].to_numpy()
    x = h[ix, -3::2, :5]
    delta = xyz[:, None, None, :] - x[..., :3]
    np.testing.assert_allclose(np.linalg.norm(delta, axis=3), line)
    live = x[:, -1, :, 5] > 0
    assert (live <= (x[:, 0, :, 5] > 0)).all()
    assert live[z.target >= 0, z.target[z.target >= 0]].all()
    # Horizontal bearing avoids assuming the bomb's resting height.
    yaw = np.deg2rad(x[:, -1, :, 3])
    direction = np.arctan2(delta[:, 1, :, 1], delta[:, 1, :, 0])
    aim = np.cos(direction - yaw)
    progress = (nav[:, 0] - nav[:, 1]).clip(-250, 250)
    velocity = x[:, 1, :, :3] - x[:, 0, :, :3]
    velocity *= np.minimum(1, 250 / np.linalg.norm(velocity, axis=2, keepdims=True).clip(min=1))
    future = np.linalg.norm(delta[:, 1] - velocity, axis=2)
    # Cycle among living teammates only, preserving the within-side distribution.
    alt = np.tile(np.arange(5), (len(ix), 1))
    for i, row in enumerate(live):
        alt[i, row] = np.roll(alt[i, row], 1)
    r = np.arange(len(ix))[:, None]
    dist = nav[:, 1]
    values = dict(
        route=dist,
        line=line[:, 1],
        aim=-aim,
        approach=-progress,
        line_future=future,
        route_move=dist - progress,
        route_away=dist + progress,
        route_peer_move=dist - progress[r, alt],
        route_aim=dist - 250 * aim,
        route_peer_aim=dist - 250 * aim[r, alt],
        peer_route=dist[r, alt],
    )
    predictions = {}
    for name, cost in values.items():
        valid = np.where(live, cost, np.inf)
        best = valid.min(1, keepdims=True)
        assert np.isfinite(best).all()
        top = valid == best
        predictions[name] = top / top.sum(1, keepdims=True)
    predictions["uniform"] = live / live.sum(1, keepdims=True)
    return live, predictions


def main():
    base = OUT.parent / "chimera12"
    d = pd.read_csv(base / "rows.csv")
    z = labels(d)
    live, p = scores(z, np.load(base / "history.npy", mmap_mode="r"))
    choices = (live.sum(1) > 1) & (z.target >= 0)
    assert not z[(z.wait > 0) & (z.wait <= 320)].duplicated(["series", "demo", "round", "tick"]).any()
    print("Windows, pickups, multiple choices", len(z), z.wait.gt(0).sum(), choices.sum())
    rows = []
    for time, mask in [
        ("first", z["first"]),
        ("first_later", z["first"] & (z.wait > 320)),
        ("within5", z.wait <= 320),
        ("within5_age1", (z.wait <= 320) & (z.age >= 1)),
    ]:
        for group, use in [
            ("all", mask),
            ("death", mask & z.death),
            ("other", mask & ~z.death),
            ("other_new", mask & ~z.death & (z.target != z.source)),
        ]:
            ix = np.flatnonzero(use & choices)
            if not len(ix):
                continue
            target = z.target.to_numpy()[ix]
            ref = p["route"][ix, target]
            for key, pred in p.items():
                hit = pred[ix, target]
                gap = pd.Series(hit - ref).groupby(z.series.to_numpy()[ix]).mean()
                rows.append(
                    dict(
                        scope=time,
                        group=group,
                        model=key,
                        choices=len(ix),
                        same_player=(target == z.source.to_numpy()[ix]).sum(),
                        hits=hit.sum(),
                        accuracy=hit.mean(),
                        route_accuracy=ref.mean(),
                        disagree=(pred[ix] != p["route"][ix]).any(1).sum(),
                        better=(hit > ref).sum(),
                        worse=(hit < ref).sum(),
                        tied_top=(pred[ix].max(1) < 1).sum(),
                        series=len(gap),
                        series_gain=gap.mean(),
                        series_better=(gap > 0).sum(),
                        series_worse=(gap < 0).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "groundnear.csv", index=False)
    print(out[out.group == "all"].pivot(index="model", columns="scope", values="accuracy").round(4))


if __name__ == "__main__":
    main()
