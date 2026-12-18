"""Recent shooter vs live opponents with and without steps within one second.

Potential reception uses interpolated 8 Hz shooter pose, latest step
per half-second bin, recorded radius. Visibility includes static rays,
viewport, smoke and flash. Labels are pair-specific firearm HP hits.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def observations():
    base = OUT.parent / "chimera12"
    scored = pd.read_csv(base / "rows.csv")
    d = pd.concat([scored, pd.read_csv(base / "extra/rows.csv")], ignore_index=True)
    snd = np.load(OUT / "demosound-local.npz")
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    view = np.load(OUT / "pastview-local.npz")["possible"]
    fire = np.load(OUT / "fireclock-local.npz")["age"]
    live = pose[:, -1, :, 5] > 0
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    shot = (fire >= 0) & (fire < 64) & live & snd["available"][:, None]
    r, i, j = np.where(shot[:, :, None] & live[:, None] & rival)
    age = fire[r, i]
    s = snd["events"][r, -2:, j, 1]
    delay = s[..., 1].astype(int) + [32, 0]
    t = 16 - delay // 8
    a = pose[r[:, None], t, i[:, None], :3]
    b = pose[r[:, None], t - 1, i[:, None], :3]
    listener = a + (b - a) * ((delay % 8) / 8)[..., None]
    inside = (s[..., 0] > 0) & (np.linalg.norm(listener - s[..., 3:], axis=2) <= s[..., 2])
    delta = pose[r, -1, j, :3] - pose[r, -1, i, :3]
    angle = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    err = abs((angle - pose[r, -1, i, 3] + 180) % 360 - 180)
    hit = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[r, i, j, 0]
    x = pose[r, :, j]
    recent = (fire[r, j] >= 0) & (fire[r, j] < 64)
    return pd.DataFrame(
        dict(
            series=d.series.to_numpy()[r],
            scored=r < len(scored),
            event=10 * r + i,
            side=i // 5,
            shooter=i,
            target=j,
            round_id=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
            shot_age=age,
            dist=np.linalg.norm(delta, axis=1),
            angle=err,
            visible=view[r, -1, i, j],
            reverse=view[r, -1, j, i],
            prior=view[r, -3:-1, i, j].any(1),
            speed=np.linalg.norm(x[:, -1, :2] - x[:, -5, :2], axis=1) * 2,
            prior_speed=np.linalg.norm(x[:, -5, :2] - x[:, -9, :2], axis=1) * 2,
            hp=x[:, -1, 5],
            recent=recent,
            injured=x[:, -1, 5] < x[:, -9, 5],
            step=(s[..., 0] > 0).any(1),
            reach=inside.any(1),
            before=(inside & (delay > age[:, None])).any(1),
            after=(inside & (delay < age[:, None])).any(1),
            hit1=(hit > 0) & (hit <= 64),
            hit2=(hit > 0) & (hit <= 128),
        )
    )


def match(g, mode):
    # Same shooter and forecast wherever possible. Separate sensitivity
    # analysis matches slot or side within series across rounds. Slot
    # is roster order, not a guarantee of the same player.
    cols = ["event", "visible"] if mode.startswith("same") else ["series", "shooter", "visible", "recent"]
    if mode == "side":
        cols[1] = "side"
    pairs = []
    if mode.startswith("same"):
        a = g[g.reach].reset_index()
        b = g[~g.step].reset_index()
        m = a.merge(b, on=cols)
        distance = abs(m.dist_x - m.dist_y)
        angle = abs(m.angle_x - m.angle_y)
        m["cost"] = distance / 200 + angle / 30
        ok = (distance <= 200) & (angle <= 30)
        if mode == "same_speed":
            speed = abs(m.speed_x - m.speed_y)
            ok &= speed <= 50
            m["cost"] += speed / 50
        z = m[ok].sort_values("cost").drop_duplicates("event")
        return z.index_x.to_numpy(), z.index_y.to_numpy()
    for _, p in g.groupby(cols):
        a, b = p[p.reach], p[~p.step]
        if a.empty or b.empty:
            continue

        def gap(key, a=a, b=b):
            return abs(a[key].to_numpy()[:, None] - b[key].to_numpy())

        limits = dict(dist=120, shot_age=20, angle=15, speed=50, prior_speed=80, hp=40)
        diffs = [gap(key) / scale for key, scale in limits.items()]
        use = (gap("round_id") > 0) & (np.maximum.reduce(diffs) <= 1)
        for key in ["reverse", "prior", "injured"]:
            use &= a[key].to_numpy()[:, None] == b[key].to_numpy()
        ii, jj = np.where(use)
        seen = set()
        for k in np.argsort(sum(diffs)[ii, jj]):
            x, y = a.index[ii[k]], b.index[jj[k]]
            if x not in seen and y not in seen:
                pairs.append((x, y))
                seen.update((x, y))
    return np.array(pairs, dtype=int).reshape(-1, 2).T


def main():
    f = observations()
    print(len(f), f.reach.sum())
    rows = []
    for name, cond in dict(
        all=f.step | ~f.step,
        before=f.before | ~f.step,
        after=f.after | ~f.step,
        scored=f.scored,
        extra=~f.scored,
        recent=f.shot_age < 32,
    ).items():
        for mode in ("same", "same_speed", "adjusted", "side"):
            ii, jj = match(f[cond], mode)
            for label, mask in dict(
                all=np.ones(len(ii), bool), hidden=~f.visible.to_numpy()[ii], visible=f.visible.to_numpy()[ii]
            ).items():
                if not mask.any():
                    continue
                a = f.loc[ii[mask]].reset_index(drop=True)
                b = f.loc[jj[mask]].reset_index(drop=True)
                assert (a.visible == b.visible).all() and (a.series == b.series).all()
                for seconds in (1, 2):
                    key = f"hit{seconds}"
                    delta = a[key].astype(int) - b[key].astype(int)
                    by = delta.groupby(a.series).agg(["sum", "size"]).to_numpy()
                    ids = np.random.default_rng(16).integers(0, len(by), (3000, len(by)))
                    num, den = by[ids].sum(1).T
                    low, high = np.quantile(num / den, [0.025, 0.975])
                    row = dict(
                        group=name,
                        mode=mode,
                        visibility=label,
                        seconds=seconds,
                        pairs=len(a),
                        series=len(by),
                        step_hit=a[key].mean(),
                        quiet_hit=b[key].mean(),
                        difference=delta.mean(),
                        lower=low,
                        upper=high,
                    )
                    for col in ("dist", "speed", "prior_speed", "angle", "shot_age", "recent", "injured"):
                        row["step_" + col] = a[col].mean()
                        row["quiet_" + col] = b[col].mean()
                    rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stepspray.csv", index=False)
    print(
        out[(out.group == "all") | ((out.visibility == "all") & (out.seconds == 2))]
        .iloc[:, :15]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
