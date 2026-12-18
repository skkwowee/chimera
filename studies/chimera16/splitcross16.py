"""Three-second death of a sole CT within 750 nav units of the carrier-near site.

All pressure proxies and damage history end at cutoff. Cross-angle means
at least two living attackers separated >=45 degrees in horizontal bearing
from the defender. Path projection means a clear ray under at least one
joint movement option in the next second, freezing flash and smoke.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    _, h, _, _ = development()
    path = np.load(OUT / "forkpath-local.npz")
    ix = np.flatnonzero(path["source"][: len(dev)] > 0)
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    dist = path["dist"][ix, :, -1, :, 0]
    rows = np.arange(len(ix))
    site = dist[rows, :, c].argmin(1)
    only = (dist[rows, site, 5:] <= 750) & (h[ix, -1, 5:, 5] > 0)
    use = only.sum(1) == 1
    r = ix[use]
    j = only[use].argmax(1) + 5
    live = h[r, -1, :5, 5] > 0
    x = h[r, -1, :5, :2] - h[r, -1, j, None, :2]
    unit = x / np.linalg.norm(x, axis=2, keepdims=True).clip(min=1)
    degrees = np.rad2deg(np.arccos((unit @ unit.swapaxes(1, 2)).clip(-1, 1)))
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[r, -4:].any(1)
    a = np.arange(len(j))
    recent = hit[a, :5, j].any(1) | hit[a, j, :5].any(1)
    ev = np.load(OUT / "outcomes-local.npz")
    when = ev["when"][r, j]
    who = ev["who"][r, j]
    kill = (when > 0) & (when <= 192) & (who >= 0) & (who < 5)
    data = np.load(OUT / "splitall-local.npz")
    lookup = np.full(len(h), -1, int)
    lookup[data["use"]] = np.arange(len(data["use"]))
    t = lookup[r]
    linked = t >= 0
    empty = linked & ~((data["after"][t, 0] <= 750) & data["live"][t]).any(1)
    lost = empty & kill
    print("scored sole, linked, kills, vacant kills", len(r), linked.sum(), kill.sum(), lost.sum())
    nav = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[r, -1, :5, j, 3]
    view = np.load(OUT / "pastview-local.npz")
    visible = view["possible"][r, -1, :5, j]
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[r[:, None], 5 * np.arange(5) + j[:, None] % 5, 0, :2]
    clear = ~view["smoke"][r, -1, :5, j] & (view["flash"][r, -1, :5] <= 0)
    projected = visible | (grid.any((2, 3, 4)) & clear)
    # The same defender path and horizon must allow both attacker rays.
    paths = grid.any(3).reshape(len(r), 5, 8) & clear[..., None]
    joint = np.concatenate([paths, visible[..., None]], axis=2) & live[..., None]
    carrier = dist[rows, site, c][use]
    output = []
    for mode, threat in dict(
        now=visible,
        projected=projected,
        joint=projected,
        nav750=nav <= 750,
        nav1000=nav <= 1000,
        nav1250=nav <= 1250,
        combined=projected | (nav <= 1000),
    ).items():
        m = threat & live
        angle = np.where(m[:, :, None] & m[:, None, :], degrees, 0).max((1, 2))
        credited = kill & m[a, who.clip(0, 4)]
        count = m.sum(1)
        if mode == "joint":
            count = joint.sum(1).max(1)
            coexist = (joint[:, :, None] & joint[:, None, :]).any(3)
            angle = np.where(coexist, degrees, 0).max((1, 2))
        for name, flag in dict(
            all=np.ones(len(r), bool),
            recent=recent,
            quiet=~recent,
            no_damage=~hit.any((1, 2)),
            unseen=~recent & ~(view["possible"][r, -3:, :5, j] | view["possible"][r, -3:, j, :5]).any((1, 2)),
            hidden=~recent & ~visible.any(1),
            close_quiet=~recent & (carrier <= 1250),
        ).items():
            for key, mask in dict(
                any=np.ones(len(r), bool),
                none=count == 0,
                one=count == 1,
                multiple=count >= 2,
                aligned=(count >= 2) & (angle < 45),
                cross=(count >= 2) & (angle >= 45),
                wide=(count >= 2) & (angle >= 90),
            ).items():
                k = flag & mask
                if not k.any():
                    continue
                output.append(
                    dict(
                        mode=mode,
                        history=name,
                        pressure=key,
                        n=k.sum(),
                        series=dev.series.iloc[r[k]].nunique(),
                        kills=kill[k].sum(),
                        risk=kill[k].mean(),
                        credited=credited[k].sum(),
                        linked=linked[k].sum(),
                        vacant_deaths=lost[k].sum(),
                        vacant_rate=lost[k].sum() / linked[k].sum() if linked[k].any() else np.nan,
                        mean_hp=h[r[k], -1, j[k], 5].mean(),
                        mean_carrier=carrier[k].mean(),
                        nearest=np.where(live[k], nav[k], np.inf).min(1).mean(),
                    )
                )
    table = pd.DataFrame(output)
    table.to_csv(OUT / "splitcross.csv", index=False)
    print(
        table[table["mode"].isin(["projected", "nav1000", "combined"]) & table.history.isin(["recent", "quiet"])]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
