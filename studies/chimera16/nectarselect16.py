"""Nectar. On the same Race calls how would simple ranking rules do?
Use Chain to select first alert clocks. Change only who we nominate
among the quiet teammates at that point. All methods have exactly
the same denominator. Require a unique earliest eligible firing player
at least one second after the kill. Firing does not establish a target.
Also count first unique damage to the original killer by that nominee,
and converting it into a kill while still alive through the common end.
Development only, post hoc comparison with fixed calls.
"""

import numpy as np
import pandas as pd
from nectarrank16 import integrate
from nectarscore16 import OUT, SPLITS, bootstrap, development, first, load, masks, read, targets, unpack


def main():
    z, _ = load()
    d = development()[0]
    t = targets(z)
    rows = []
    for s in SPLITS:
        i, p, _ = read(z, s, "chain")
        use = masks(z, t, i)["multiple"]
        b = np.flatnonzero(use.any(1))
        h = z["i"][i]
        slots = (1 - h // 5)[:, None] * 5 + np.arange(5)
        r = z["r"][i]
        a = np.arange(len(i))
        valid = use[a[:, None], slots]
        clock = unpack(z, i, p)[0][a[:, None], slots].astype(float) * valid[:, :, None]
        late = integrate(clock)[:, :, 3:].sum(2)
        prob = late.max(1)
        e = b[prob[b] >= 0.25]
        ix = e[first(r[e], z["tick"][i[e]], prob[e])]
        assert len(np.unique(r[ix])) == len(ix)
        now = z["x"][i, 1]
        ray = now[a, h, None, :3] - now[a[:, None], slots, :3]
        before = z["x"][i, 0]
        delta = before[a, h, None, :3] - before[a[:, None], slots, :3]
        dist = np.linalg.norm(ray, axis=2)
        yaw, pitch = np.deg2rad(now[a[:, None], slots, 3:5]).transpose(2, 0, 1)
        look = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
        align = (ray * look).sum(2) / dist.clip(1)
        move = np.linalg.norm(delta, axis=2) - dist
        schedules = {
            "chain": late,
            "nearest": -dist,
            "facing": align,
            "closing": move,
            "anytime": clock.sum(2),
            "individual": clock[:, :, 3:].sum(2),
        }
        when = np.where(valid, t["first"][i[:, None], slots], 193)
        early = when.min(1)
        best = (when == early[:, None]) & (early[:, None] >= 64) & (early[:, None] <= 192)
        best &= (best.sum(1) == 1)[:, None]
        checks = {}
        for name, score in schedules.items():
            choice = np.where(valid, score, -np.inf).argmax(1)
            actor = slots[ix, choice[ix]]
            hit = best[ix, choice[ix]]
            target = t["unique"][i[ix], actor] & (t["foe"][i[ix], actor] == h[ix])
            safe = t["status"][i[ix], actor] == 4
            checks[name] = hit
            rows.append(
                dict(
                    split=s,
                    model=name,
                    n=len(ix),
                    eligible=len(np.unique(r[b])),
                    hits=hit.sum(),
                    false=(~hit).sum(),
                    possible=best[ix].sum(),
                    pred=prob[ix].mean(),
                    first_hp=(hit & target).sum(),
                    safe=(hit & target & safe).sum(),
                    **bootstrap(d, r[ix])(checks["chain"] * 1.0 - hit),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "nectarselect.csv", index=False, float_format="%.10f")
    print(out.head(6).to_string(index=False))


if __name__ == "__main__":
    main()
