"""Audit the highest scoring ally per non-overlapping injury, no retraining.
Use pre-injury poses -17 and -1. Speed is horizontal displacement / .25s.
Turn-only improvement rotates aim at fixed current positions. Translation
moves both players holding earlier orientation. Static eye and body heights.
No response means no ally damaged the shooter within 32 ticks. Exploratory
abstentions only. Two splits reuse development injuries. Series omission
ranges describe sensitivity at fixed scores, not independent confirmation.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def axis(p):
    yaw, pitch = np.deg2rad(p[:, 3:5]).T
    return np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]


def angle(a, b):
    dot = (a * b).sum(1) / np.linalg.norm(b, axis=1).clip(min=1e-8)
    return np.rad2deg(np.arccos(dot.clip(-1, 1)))


def target(p, q):
    vec = q[:, :3] - p[:, :3]
    vec[:, 2] -= 19
    return vec


def main():
    d = load_forecasts()[0]
    z = dict(np.load(OUT / "allhit-local.npz"))
    ref = pd.read_csv(OUT / "allspace.csv").query("scope=='spaced' and level==.2").set_index(["split", "model"])
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"allspace-{split}-local.npz")
        ev, k, start, rev, keep = [cache[key] for key in ("ev", "k", "start", "rev", "keep")]
        assert keep.sum() == 4434
        rd = z["r"][ev]
        series = d.series.to_numpy()[rd]
        ally = z["reply"][ev[rev], k]
        lag = np.minimum.reduceat(ally, start)
        other = np.minimum.reduceat(z["incoming"][ev[rev], k], start)
        first = lag < other
        for model in ("ray", "sequence", "spaced"):
            p = cache[model]
            best = np.lexsort((k, -p, rev))[start]
            score = p[best]
            hit = first & (ally[best] == lag)
            x, old = z["pose"][ev, :, k[best]].transpose(1, 0, 2).astype(float)
            y, past = z["pose"][ev, :, z["i"][ev]].transpose(1, 0, 2).astype(float)
            speed = np.linalg.norm(x[:, :2] - old[:, :2], axis=1) * 4
            err = angle(axis(x), target(x, y))
            frozen = angle(axis(old), target(x, y))
            before = angle(axis(old), target(old, past))
            turn = frozen - err
            move = before - frozen
            rotation = angle(axis(x), axis(old))
            groups = dict(
                all=keep,
                slow=speed < 80,
                moving=speed >= 80,
                fast=speed >= 160,
                not_fast=speed < 160,
                steady=rotation < 5,
                turning=rotation >= 5,
                turned_in=turn >= 2,
                turned_out=turn <= -2,
                not_turned_out=turn > -2,
                translated_in=move >= 2,
                translated_out=move <= -2,
                improved=before - err >= 2,
                worse=before - err <= -2,
                aligned=err <= 5,
                both_aligned=(before <= 5) & (err <= 5),
                moving_aligned=(speed >= 80) & (err <= 5),
                slow_aligned=(speed < 80) & (err <= 5),
            )
            for threshold in (0, 0.2):
                base = keep & (score >= threshold)
                if threshold:
                    assert (base.sum(), hit[base].sum()) == tuple(ref.loc[(split, model), ["calls", "hits"]])
                for group, mask in groups.items():
                    m = base & mask
                    if not m.any():
                        continue
                    ds = []
                    for s in np.unique(series[base]):
                        b = base & (series != s)
                        if (b & mask).any():
                            ds.append(hit[b & mask].mean() - hit[b].mean())
                    no = lag > 32
                    beaten = ~no & ~first
                    wrong = first & ~hit
                    assert (no | beaten | wrong | hit).all()
                    good = m & hit
                    rows.append(
                        dict(
                            split=split,
                            model=model,
                            level=threshold,
                            group=group,
                            calls=m.sum(),
                            rounds=np.unique(rd[m]).size,
                            series=np.unique(series[m]).size,
                            ally_first=first[m].sum(),
                            hits=good.sum(),
                            false_calls=(~hit[m]).sum(),
                            no_response=no[m].sum(),
                            lost_or_tied=beaten[m].sum(),
                            wrong_helper=wrong[m].sum(),
                            forecast=score[m].mean(),
                            rate=hit[m].mean(),
                            retention=good.sum() / hit[base].sum(),
                            drop_low=min(ds) if ds else np.nan,
                            drop_high=max(ds) if ds else np.nan,
                            median_lead_s=np.median(lag[good]) / 64 if good.any() else np.nan,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allturn.csv", index=False)
    print(out.query("model=='ray' and level==.2").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
