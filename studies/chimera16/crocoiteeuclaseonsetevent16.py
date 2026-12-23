"""Freeze geometry at the last 8-tick sample strictly before a cue.
Compare candidates within the same observer, clock and round.
Later views, shots and casualties are outcomes only."""

import numpy as np
from crocoitebondscore16 import OUT
from crocoiteeuclasecuesight16 import aligned
from crocoiteeuclaseonsetinput16 import ROOT, keys, sample
from crocoiteeuclaseray16 import degrees
from crocoitephenakiteroll16 import RAW, RAY

FILE = ROOT / "crocoiteeuclaseonsetevent-local.npz"


def main():
    z = sample()
    log = keys()
    with np.load(RAW) as a, np.load(RAY) as c, np.load(OUT / "popfire-local.npz") as f:
        s = a["s"]
        np.testing.assert_array_equal(s, c["s"])
        x = np.concatenate([z["x"][s, 4:8], a["x"]], 1)
        line = aligned(z, s, c)
        rnd, tick, src, dst, gun, kind, amt = f["events"].T
    np.testing.assert_array_equal(z["off"][4:], np.arange(5) * 8)
    match = z["r"][s].astype(np.int64)
    start = z["t"][s]
    valid = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    for name, mask in (("damage", (kind == 0) & (amt > 0)), ("kill", kind == 1)):
        k = valid & mask
        log[name] = np.sort((rnd[k].astype(np.int64) * 100 + 10 * src[k] + dst[k]) * 10**7 + tick[k])
        if name == "damage":
            log["hurt"] = np.sort((rnd[k].astype(np.int64) * 100 + dst[k]) * 10**7 + tick[k])

    def lag(name, ref):
        stream = log[name]
        return (np.r_[stream, 10**18][np.searchsorted(stream, ref, "right")] - ref).clip(max=1024)

    def age(name, ref):
        stream = log[name]
        return (ref - np.r_[-(10**16), stream][np.searchsorted(stream, ref, "right")]).clip(max=1024)

    output = {}

    for name in ("fire", "foot"):
        parts = []
        for h in range(2, 12):
            ref = 100 * match * 10**7 + start + 8 * h
            clock = ref[:, None] + np.arange(10) * 10**7
            on = lag(name + "_start", clock)
            now = x[:, h]
            alive = now[:, :, 5] > 0
            side = np.arange(10) < 5
            keep = alive[:, :, None] & alive[:, None, :] & (side[:, None] != side) & (on[:, None, :] <= 8)
            q, u, v = np.where(keep)
            if not len(q):
                continue
            when = on[q, v]
            before = degrees(now)
            target = 5 * (1 - u[:, None] // 5) + np.arange(5)
            p = q[:, None], u[:, None], target
            angle = before[p]
            gap = np.linalg.norm(now[q[:, None], target, :3] - now[q, u, None, :3], axis=2)
            visible = line[:, h][p] & (angle <= 45) & (now[q, u, 14, None] <= 0)
            ref2 = clock[q[:, None], target]
            noise = age(name, ref2)
            quiet = (noise > 32) & (lag(name, ref2) > 8)
            slot = v % 5
            i = np.arange(len(q))
            diff = np.abs(angle - angle[i, slot, None])
            ratio = np.abs(np.log(gap.clip(1) / gap[i, slot, None].clip(1)))
            cand = quiet & alive[q[:, None], target] & ~visible & ~visible[i, slot, None]
            cand &= (diff <= 20) & (ratio <= np.log(2))
            if name == "foot":
                cand &= (
                    (gap <= 1200) & (gap[i, slot, None] <= 1200) & (age("fire", ref2) > 32) & (lag("fire", ref2) > 8)
                )
                cand &= ((age("fire", clock[q, v]) > 32) & (lag("fire", clock[q, v]) > 8))[:, None]
            alt = np.where(cand, diff / 20 + ratio / np.log(2), np.inf).argmin(1)
            w = target[i, alt]
            use = cand.any(1) & (now[q, u, 14] <= 0)
            if not use.any():
                continue
            assert (v[use] != w[use]).all()
            fields = dict(
                q=q,
                u=u,
                v=v,
                w=w,
                h=np.full(len(q), h),
                when=when,
                gap=gap[i, slot],
                angle=angle[i, slot],
                diff=diff[i, alt],
                ratio=ratio[i, alt],
                line=line[q, h, u, v],
                other_line=line[q, h, u, w],
                solo=(on[q] <= 8).sum(1) == 1,
                alive=x[q, h + 4, u, 5] > 0,
                damage=lag("hurt", clock[q, u]) <= 32,
                own=age("fire", clock[q, u]) <= 32,
            )
            for tag, k in (("cue", v), ("control", w)):
                a = before[q, u, k]
                trajectory = []
                for j in (-2, -1, 1, 2, 3, 4):
                    pose = now.copy()
                    pose[:, :, 3:5] = x[:, h + j, :, 3:5]
                    trajectory.append(degrees(pose)[q, u, k])
                past, early, one, two, three, four = trajectory

                def turn(e1, e2):
                    return (e1 - e2).clip(-30, 30)

                event = ref[q] + when
                given = event + (10 * u + k) * 10**7
                taken = event + (10 * k + u) * 10**7
                hit = lag("damage", given)
                suffer = lag("damage", taken)
                kill = lag("kill", given)
                fall = lag("kill", taken)
                fields[tag] = np.c_[
                    turn(past, a),
                    turn(early, a),
                    turn(a, one),
                    turn(one, two),
                    turn(two, three),
                    turn(three, four),
                    turn(two, four),
                    turn(two, four) - turn(past, a),
                    np.minimum(hit, suffer) <= 64,
                    kill <= 64,
                    fall <= 64,
                    hit <= 64,
                    suffer <= 64,
                ]
            parts.append({k: v[use] for k, v in fields.items()})
        for k in parts[0]:
            output[name + "_" + k] = np.concatenate([part[k] for part in parts])
        print(name, len(output[name + "_q"]), len(np.unique(output[name + "_q"])))
    np.savez(FILE, s=s, **output)


if __name__ == "__main__":
    main()
