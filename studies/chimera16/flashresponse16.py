"""Compare two teammates facing the same enemy cue in dev demos.

A cue bin ends 0.5 or 1 second before cutoff. Firing and movement compare
the adjacent 0.5 s bins, excluding the cue bin. Estimated flash time left
exceeds 0.5s at cue-bin start. Control has zero flash reports at both ends.
Shot range uses source position at bin start. Steps use latest message
radius and interpolated listener position. Neither establishes perception.
"""

import numpy as np
import pandas as pd
from flashstate16 import DEST, OUT, development, remaining
from history16 import load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    report = np.load(DEST / "observed_local.npy", mmap_mode="r")[..., 1]
    left = remaining(report)
    view = np.load(OUT / "pastview-local.npz")
    np.testing.assert_allclose(view["flash"], left[:, -9:])
    possible = view["possible"]
    gun = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    step = np.load(OUT / "demosound-local.npz")["events"][:, :, :, 1]
    rid = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    pieces = []
    for t in (-3, -2):
        assert t + 1 <= -1
        np.testing.assert_allclose(remaining(report[:, :t])[:, -1], left[:, t - 1])
        for cue, mask in [("shot", gun[:, t]), ("step", step[:, t, :, 0] > 0)]:
            r, j = np.where(mask)
            ev = step[r, t, j]
            if cue == "step":
                assert ((ev[:, 1] >= 0) & (ev[:, 1] < 32)).all()
                lag = ev[:, 1, None, None] / 32
                pos = h[r, t, :, :3] * (1 - lag) + h[r, t - 1, :, :3] * lag
                source = ev[:, 3:]
                radius = ev[:, 2]
            else:
                pos = h[r, t - 1, :, :3]
                source = h[r, t - 1, j, :3]
                radius = np.full(len(r), 1500)
            delta = source[:, None] - pos
            dist = np.linalg.norm(delta, axis=2)
            bearing = np.degrees(np.arctan2(delta[:, :, 1], delta[:, :, 0]))

            def angle(k, r=r, bearing=bearing):
                return abs((h[r, k, :, 3] - bearing + 180) % 360 - 180)

            face = angle(t - 1)
            before = angle(t - 2) - face
            after = angle(t) - angle(t + 1)

            def speed(k, r=r):
                return np.linalg.norm(h[r, k, :, :2] - h[r, k - 1, :, :2], axis=2) * 2

            prior = speed(t - 1)
            brake = prior - speed(t + 1)
            valid = (
                (np.arange(10) // 5 != j[:, None] // 5)
                & (dist <= radius[:, None])
                & (h[r, t, :, 5] > 0)
                & (h[r, t - 1, j, None, 5] > 0)
            )
            hot = valid & (left[r, t - 1] > 0.5) & (left[r, t] > 0)
            cold = valid & (report[r, t - 1] == 0) & (report[r, t] == 0)
            a, i = np.where(hot)
            gap = (
                abs(dist[a] - dist[a, i, None]) / 300
                + abs(face[a] - face[a, i, None]) / 30
                + abs(prior[a] - prior[a, i, None]) / 120
            )
            b = np.where(cold[a], gap, np.inf).argmin(1)
            ok = cold[a, b]
            a, i, b = a[ok], i[ok], b[ok]
            u = r[a]
            stable = (h[u, t + 1, i, 5] > 0) & (h[u, t + 1, b, 5] > 0)
            close = (
                (abs(dist[a, i] - dist[a, b]) <= 300)
                & (abs(face[a, i] - face[a, b]) <= 30)
                & (abs(prior[a, i] - prior[a, b]) <= 120)
            )
            hidden = ~possible[u, t, b, j[a]] & ~possible[u, t - 1, b, j[a]]
            quiet = ~gun[u, t - 1, i] & ~gun[u, t - 1, b] & ~gun[u, t, i] & ~gun[u, t, b]
            data = dict(
                cue=cue,
                r=u,
                rnd=rid[u],
                series=d.series.to_numpy()[u],
                stable=stable,
                close=close,
                hidden=hidden,
                quiet=quiet,
                long=left[u, t, i] > 0.5,
            )
            for key, k in [("flash", i), ("control", b)]:
                for col, z in [
                    ("dist", dist),
                    ("angle", face),
                    ("speed", prior),
                    ("pre_turn", before),
                    ("turn", after),
                    ("brake", brake),
                ]:
                    data[key + "_" + col] = z[a, k]
                data[key + "_pre"] = gun[u, t - 1, k].astype(float)
                data[key + "_fire"] = gun[u, t + 1, k].astype(float)
                data[key + "_dead"] = h[u, t + 1, k, 5] <= 0
            pieces.append(pd.DataFrame(data))
    f = pd.concat(pieces, ignore_index=True)
    rows = []
    for cue, g in f.groupby("cue"):
        for label, q in dict(
            all=g,
            scored=g[g.r < n],
            extra=g[g.r >= n],
            close=g[g.close],
            hidden=g[g.close & g.hidden],
            quiet=g[g.close & g.quiet],
            long=g[g.close & g.long],
        ).items():
            if not len(q):
                continue
            row = dict(
                cue=cue,
                group=label,
                pairs=len(q),
                windows=q.r.nunique(),
                rounds=q.rnd.nunique(),
                series=q.series.nunique(),
                stable=q.stable.sum(),
            )
            for key in ("flash", "control"):
                for col in ("dist", "angle", "speed", "pre", "fire", "dead", "pre_turn", "turn", "brake"):
                    use = q[q.stable] if col in ("pre_turn", "turn", "brake") else q
                    row[key + "_" + col] = use[key + "_" + col].mean()
            diff = q.flash_fire - q.flash_pre - q.control_fire + q.control_pre
            row["fire_diff"] = diff.mean()
            row["negative_series"] = (diff.groupby(q.series).mean() < 0).sum()
            row["turn_diff"] = row["flash_turn"] - row["control_turn"] - row["flash_pre_turn"] + row["control_pre_turn"]
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "flashresponse.csv", index=False)
    print(
        out[
            [
                "cue",
                "group",
                "pairs",
                "windows",
                "rounds",
                "series",
                "stable",
                "flash_fire",
                "control_fire",
                "fire_diff",
                "turn_diff",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
