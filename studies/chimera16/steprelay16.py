"""Development-only listener yaw after blocked in-radius opponent steps.

Pick the nearest eligible live teammate by distance to listener at the
strictly preceding snapshot, without using fire. Compare that player's
discharge within +/-8 ticks to no discharge by that player in that window.
Other-only requires no ally seeing the emitter but some ally seeing a
different opponent. Earlier-only requires prior sight 32 ticks earlier and
no current ally sight of emitter. Quiet excludes listener and emitter fire
in +/-32 ticks. Yaw gains over half-seconds are clipped to +/-90 degrees.
Survivor-selected observer/emitter pairs, not actual perception, communication
or shot targets. Groups overlap. All measurements precede forecast cutoff.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main(winner=False):
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "pulsefeatures-local.npz") as z:
        core = z["core"]
        r, e = np.where(core[..., 2] > 0)
        i = e // 5
        j = 5 * (1 - i // 5) + e % 5
        pre = z["before"][r, e, 1] * 90
        post = z["actual"][r, e, 1] * 90
        angle = np.degrees(np.arccos(core[r, e, 5].clip(-1, 1)))
        distance = -700 * np.log(core[r, e, 3])
        lag = (128 * core[r, e, 4]).astype(int)
    k = 7 - lag // 32
    age = (8 - k) * 32 - lag
    assert ((age >= 1) & (age <= 32) & (lag > 32) & (k >= 1)).all()
    x = h[r, k + 8]
    slots = np.arange(10)
    row = np.arange(len(r))
    ally = (slots // 5 == i[:, None] // 5) & (slots != i[:, None]) & (x[:, :, 5] > 0)
    rival = (slots // 5 == j[:, None] // 5) & (slots != j[:, None]) & (x[:, :, 5] > 0)
    dist = np.linalg.norm(x[:, :, :3] - x[row, i, None, :3], axis=2)
    v = np.load(OUT / "pastview-local.npz")["possible"]
    seen = v[r, k, :, j] & ally
    earlier = v[r, k - 1, :, j] & ally
    other = (v[r, k] & rival[:, None, :]).any(2) & ally
    fire = np.load(OUT / "pulsefine-local.npy", mmap_mode="r")[r, j]
    shot = fire[:, :, 2:7].any(2)
    quiet = ~fire[row, i].any(1) & ~fire[row, j].any(1)
    if winner:
        from retaliatescore16 import evaluate
        from routeeconomy16 import features
        from social16 import peer_index

        state, preplant = features(d, h)

        def pack(*args):
            out = np.zeros((len(d), len(args)))
            np.add.at(out, r, np.column_stack(args) * np.where(i < 5, 1.0, -1.0)[:, None])
            return out

        nearest = np.where(seen, dist, np.inf).argmin(1)
        visible = seen.any(1)
        selected = shot[row, nearest] & visible
        shifted = peer_index(ally)[row, nearest]
        available = visible & (shifted != nearest)
        alternate = available & shot[row, shifted]
        prior = visible & fire[row, nearest, 1].astype(bool)
        later = visible & fire[row, nearest, 7].astype(bool)
        base = np.c_[
            state["clock_linear"],
            pack(
                np.ones(len(r)),
                distance / 1000,
                angle / 180,
                pre / 90,
                post / 90,
                quiet,
                visible,
                available,
                earlier.any(1),
                other.any(1),
                (ally & shot).any(1),
                shot[row, i],
                shot[row, j],
            ),
        ]
        common = np.c_[base, pack(selected, alternate, prior, later)]
        models = dict(base=base, common=common)
        for name, q in dict(
            actual=selected,
            paired=selected & available,
            alternate=alternate,
            prior=prior,
            later=later,
            quiet=selected & quiet,
            any_ally=(ally & shot).any(1),
            sight_only=visible & ~selected,
        ).items():
            models[name] = np.c_[common, pack(q * post / 90)]
        models["pretrend"] = np.c_[common, pack(selected * pre / 90)]
        models["other_bearing"] = np.c_[
            common, pack(selected * np.load(OUT / "pulsefeatures-local.npz")["bearing"][r, e, 1])
        ]
        evaluate(d, models, preplant, np.bincount(r, minlength=len(d)) > 0, "steprelaywins.csv", sensitivity=True)
        return
    rows = []
    for label, eligible in [
        ("emitter", seen),
        ("other_only", other & ~seen.any(1)[:, None]),
        ("earlier_only", earlier & ~seen.any(1)[:, None]),
    ]:
        b = np.where(eligible, dist, np.inf).argmin(1)
        fired = shot[row, b]
        g = eligible.any(1)
        strata = pd.factorize(
            pd.MultiIndex.from_arrays([angle // 30, distance // 400, np.round(pre / 15), dist[row, b] // 800])
        )[0]
        for sample, mask in [
            ("all", g),
            ("scored", g & (r < n)),
            ("extra", g & (r >= n)),
            ("quiet", g & quiet),
            ("hidden_before", g & ~v[r, k, i, j]),
            ("no_other_ally_fire", g & ~(ally & shot & (slots != b[:, None])).any(1)),
        ]:
            left = np.bincount(strata, weights=mask & fired)[strata]
            right = np.bincount(strata, weights=mask & ~fired)[strata]
            for arm, w in [
                ("fire", mask & fired),
                ("silent", mask & ~fired),
                ("matched_fire", mask & fired & (right > 0)),
                ("matched_silent", (mask & ~fired) * left / right.clip(min=1)),
            ]:
                if not w.sum():
                    continue

                def avg(y, w=w):
                    return np.average(y, weights=w)

                rows.append(
                    dict(
                        sight=label,
                        sample=sample,
                        arm=arm,
                        pairs=(w > 0).sum(),
                        windows=np.unique(r[w > 0]).size,
                        angle=avg(angle),
                        pre=avg(pre),
                        post=avg(post),
                        net=avg(post - pre),
                        turn=avg(post > 13.5),
                        away=avg(post < -13.5),
                        ally_distance=avg(dist[row, b]),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "steprelay.csv", index=False, float_format="%.6f")
    print(
        df[
            df["sample"].isin(["all", "quiet", "scored", "extra"])
            & (~df.arm.str.startswith("matched") | (df["sample"] == "all"))
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    import sys

    main("--winner" in sys.argv)
