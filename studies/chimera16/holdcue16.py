"""Attribute adjusted round Brier changes to cutoff-selected window strata.

Match holdlead's step and discharge bin (lags 32..63 ticks). A step
must be within its radius. Fire is an emission, with no hearing inferred.
Use window-level forecasts only. A pair qualifies the window but need
not cause the change. Global weights stay fixed for additive attribution.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def groups(h):
    n = len(h)
    live = h[:, -1, :, 5] > 0
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    valid = live[:, :, None] & live[:, None] & rival
    ray = np.load(OUT / "fineray-local.npy", mmap_mode="r")[:n, :, :, 0]
    blocked = ~np.load(OUT / "sight-local.npy", mmap_mode="r")[:n, -1].any(-1)
    opening = valid & blocked & ray.any(-1)
    visible = valid & np.load(OUT / "pastview-local.npz")["possible"][:n, -1]
    assert not (visible & opening).any()
    pos = h[:, -1, :, :3]
    diff = pos[:, None] - pos[:, :, None]
    yaw = np.rad2deg(np.arctan2(diff[..., 1], diff[..., 0]))
    aimed = abs((yaw - h[:, -1, :, None, 3] + 180) % 360 - 180) <= 10
    e = np.load(OUT / "demosound-local.npz")["events"][:n, -2, :, 1]
    frac = e[:, None, :, 1:2] / 32
    listener = h[:, -2, :, None, :3] * (1 - frac) + h[:, -3, :, None, :3] * frac
    step = (e[:, None, :, 0] > 0) & (np.linalg.norm(listener - e[:, None, :, 3:], axis=3) <= e[:, None, :, 2])
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n, -2, None, :] > 0
    result = {}
    for name, m in dict(
        live=valid,
        opening=opening,
        visible=visible,
        aimed=aimed & valid,
        aimed_open=aimed & opening,
        aimed_visible=aimed & visible,
    ).items():
        active = m.any((1, 2))
        s = (m & step).any((1, 2))
        g = (m & fire).any((1, 2))
        for label, use in dict(
            all=active,
            step=s,
            fire=g,
            either=s | g,
            quiet=active & ~(s | g),
            step_only=s & ~g,
            fire_only=g & ~s,
            both=s & g,
        ).items():
            result[name, label] = use
    for label, o, v in [("geometry", opening, visible), ("aligned", opening & aimed, visible & aimed)]:
        a, b = o.any((1, 2)), v.any((1, 2))
        for key, flag in dict(open_only=a & ~b, visible_only=b & ~a, both=a & b, neither=~(a | b)).items():
            result[label, key] = flag
    result["overall", "all"] = np.ones(n, bool)
    return result


def main():
    base = OUT.parent / "chimera12"
    d = pd.read_csv(base / "rows.csv")
    masks = groups(np.load(base / "history.npy", mmap_mode="r"))
    keys = ["series", "demo", "round"]
    n = d.groupby(keys).series.transform("size")
    rounds = d.drop_duplicates(keys).groupby("series").size()
    w = (1 / (n * d.series.map(rounds) * len(rounds))).to_numpy()
    np.testing.assert_allclose(w.sum(), 1)
    series = pd.factorize(d.series)[0]
    y = d.win.to_numpy()
    rows = []
    for split in ["teams", "maps"]:
        pred = dict(np.load(OUT / f"holdwin-{split}-local.npz"))
        for z in pred.values():
            assert z.shape == y.shape and np.isfinite(z).all()
        if "motion" in pred:
            np.testing.assert_allclose(pred["ref"], pred["motion"])
        for ref, model in [("ref", k) for k in pred if k not in ("ref", "motion")] + [
            ("control", "forward"),
            ("forward", "hold"),
            ("prior", "hold"),
            ("forward", "older"),
            ("forward", "peer"),
        ]:
            old = (pred[ref] - y) ** 2
            gain = old - (pred[model] - y) ** 2
            for (name, group), m in masks.items():
                if not m.any():
                    continue
                share = w[m].sum()
                contribution = w[m] @ gain[m]
                totals = np.bincount(series[m], weights=w[m] * gain[m])
                rows.append(
                    dict(
                        split=split,
                        control=ref,
                        model=model,
                        scope=name,
                        group=group,
                        windows=m.sum(),
                        share=share,
                        series=np.unique(series[m]).size,
                        positive=(totals > 0).sum(),
                        delta=contribution / share,
                        contribution=contribution,
                        brier=w[m] @ old[m] / share - contribution / share,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "holdcue.csv", index=False)
    print(
        out[
            (out.scope == "overall")
            | (
                (out.control == "ref")
                & (out.model == "hold")
                & (
                    (out.scope == "geometry")
                    | (
                        out.scope.isin(["aimed_open", "visible", "opening"])
                        & out.group.isin(["all", "either", "quiet", "step", "fire"])
                    )
                )
            )
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
