"""Shooter windows with an opposing retreat and distinct teammate cover.

First firing bin after at least half a second quiet. Compare the half
second immediately before and after that bin, holding the shooter's
position fixed for retreat. Require all actors alive through cutoff.
Later deaths are first observed in the five seconds after cutoff.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import DEST, OUT, development, load_forecasts
from social16 import peer_index


def main():
    dev = load_forecasts()[0]
    _, h, _, _ = development()
    n = len(dev)
    h = h[:n, -5:]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n] > 0
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:]
    view = np.load(OUT / "pastview-local.npz")["possible"][:n, -5:]
    kind, clip, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:n].transpose(3, 0, 1, 2)
    ready = (kind >= 4) & (clip > 0) & (reload == 0)
    live = h[:, -1, :, 5] > 0
    peer = peer_index(live)
    t = fire.argmax(1)
    r, j = np.where(live & (t >= 1) & (t <= 2))
    t = t[r, j]
    enemy = live[r] & (np.arange(10) // 5 != j[:, None] // 5)
    focus = h[r, t + 1, j, :3]
    dist = np.linalg.norm(h[r, t + 1, :, :3] - focus[:, None], axis=2)
    engaged = (view[r, t, j] | view[r, t + 1, j] | (hit[r, t, j] > 0)) & enemy
    damaged = hit[r, t, j] > 0
    idx = np.arange(len(r))
    z = np.load(OUT / "outcomes-local.npz")
    died = z["when"][r, j] > 0
    killer = z["who"][r, j]

    def snapshot(time):
        x = h[r, time]
        aim = degrees(x)[idx, :, j]
        line = np.linalg.norm(x[:, :, :2] - focus[:, None, :2], axis=2)
        seen = view[r, time, :, j]
        armed = ready[r, time] & enemy
        return line, dict(
            visible=seen & enemy,
            cover=seen & armed & (aim <= 20),
            aim=armed & (aim <= 20),
            paired_aim=armed & (aim <= 20),
            peer_aim=armed & (degrees(x)[idx, :, peer[r, j]] <= 20),
            peer=armed & view[r, time, :, peer[r, j]] & (degrees(x)[idx, :, peer[r, j]] <= 20),
        )

    prev, _ = snapshot(t - 1)
    before, old = snapshot(t)
    start, _ = snapshot(t + 1)
    end, new = snapshot(t + 2)
    assert len(set(zip(r, j, strict=True))) == len(r)
    rows = []
    for scope, candidates in dict(
        near=enemy & (dist <= 1000),
        engaged=engaged,
        hurt=damaged & enemy,
        no_damage=enemy & (dist <= 1000) & ~damaged.any(1)[:, None],
    ).items():
        target = np.where(candidates, dist, np.inf).argmin(1)
        helpers = enemy & (np.arange(10) != target[:, None])
        valid = candidates.any(1) & helpers.any(1)
        prior = (before - prev)[idx, target] > 30
        retreat = (end - start)[idx, target] > 30
        for name in old:
            possible = valid & (peer[r, j] != j) if name in ("peer", "paired_aim", "peer_aim") else valid
            pre = (old[name] & helpers).any(1)
            post = (new[name] & helpers).any(1)
            initial = prior & pre
            joint = retreat & post
            exact = died & (killer >= 0) & helpers[idx, killer.clip(min=0)] & new[name][idx, killer.clip(min=0)]
            for label, mask in dict(
                all=possible,
                retreat_cover=possible & joint,
                retreat_only=possible & retreat & ~post,
                cover_only=possible & post & ~retreat,
                neither=possible & ~(retreat | post),
                new_cover=possible & joint & ~pre,
            ).items():
                if not mask.any():
                    continue
                rows.append(
                    dict(
                        scope=scope,
                        model=name,
                        group=label,
                        n=mask.sum(),
                        series=dev.series.iloc[r[mask]].nunique(),
                        prior_retreat=prior[mask].sum(),
                        post_retreat=retreat[mask].sum(),
                        before=initial[mask].sum(),
                        after=joint[mask].sum(),
                        prior_rate=initial[mask].mean(),
                        post_rate=joint[mask].mean(),
                        gained=(joint & ~initial & mask).sum(),
                        lost=(initial & ~joint & mask).sum(),
                        shooter_deaths=died[mask].sum(),
                        death_rate=died[mask].mean(),
                        cover_kills=exact[mask].sum(),
                        shooter_hp=h[r[mask], -1, j[mask], 5].mean(),
                    )
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "shotcover.csv", index=False)
    print(
        tab[(tab.group == "all") | ((tab.model == "cover") & (tab.scope.isin(["near", "engaged"])))]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
