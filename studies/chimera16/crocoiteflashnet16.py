"""Repeated live-duel updates on the originally hidden allies.
Use the same eligible rows for all feature controls. First response only."""

import numpy as np
from crocoiteflashline16 import FILE as LINES
from crocoitepivothelp16 import events, k, m
from crocoiterescuenet16 import ROOT, at, degrees, development, features, fit, g, layout, sample, timing, torch

FILE = ROOT / "crocoiteflashnet-update-local.npz"
NAMES = ["reply", "before", "late", "death", "trade", "shot", "quick", "finish", "loss"]


def prepare(z):
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    keep = masks["hidden"]
    baseline = features(z, w, slot, pos, group, xx)("full")[keep]
    hit = pack(keep)[2][pos >= 0][keep]
    with np.load(LINES) as f:
        np.testing.assert_array_equal(w, f["w"])
        np.testing.assert_array_equal(slot, f["slot"])
        line = f["line"][:, keep]
        wall = f["wall"][:, keep]
        hs = f["hs"][:-1]
    s = w[keep]
    who = slot[keep]
    i = z["i"][s]
    j = z["j"][s]
    end = np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1)
    log = k.events()
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, t, src, dst, gun, kind, _ = f["events"].T
        ok = (kind == 1) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
        log["finish"] = np.sort((100 * rr[ok].astype(np.int64) + 10 * src[ok] + dst[ok]) * 10**7 + t[ok])

    def delay(name, code, h):
        key = (100 * z["r"][s].astype(np.int64) + code) * 10**7 + z["t"][s]
        v = log[name]
        return np.append(v, 10**17)[np.searchsorted(v, key + h + 1)] - key

    own = delay("dead", who, 16)
    enemy, victim = timing(z)
    victim = victim[s]
    enemy = enemy[s]
    finish = delay("finish", 10 * who + i, 16)
    loss = delay("finish", 10 * i + j, 16)
    count = events(z)
    select = np.searchsorted(np.flatnonzero(keep), take)
    opening = np.full(len(s), -1)
    opening[select] = np.arange(len(take))
    rows = []
    blocks = []
    for n, h in enumerate(hs):
        x = at(z, h)
        prior = at(z, h - 8)
        active = (h < own) & (h < enemy) & (h < victim) & (h < hit) & (h <= end)
        active &= (x[s, who, 5] > 0) & (x[s, i, 5] > 0) & (x[s, j, 5] > 0)
        horizon = np.minimum(h + 32, end)
        reply = hit <= horizon
        shot = delay("shot", who, h)
        y = np.c_[
            reply,
            reply & (hit < victim),
            reply & (hit >= victim),
            victim <= horizon,
            (loss < finish) & (finish <= horizon),
            shot <= horizon,
            hit <= np.minimum(h + 8, end),
            finish <= horizon,
            loss <= horizon,
        ]
        angle = degrees(x)
        prev = degrees(prior)

        def aim(a, c, angle=angle, s=s):
            return np.exp(-angle[s, a, c] / 12)

        def dist(a, c, x=x, s=s):
            return np.linalg.norm(x[s, a, :3] - x[s, c, :3], axis=1)

        def motion(a, x=x, prior=prior, s=s):
            return np.linalg.norm(x[s, a, :3] - prior[s, a, :3], axis=1)

        pose = np.c_[
            aim(who, i),
            aim(i, who),
            dist(who, i),
            dist(who, j),
            x[s, who, 5],
            x[s, who, 8].clip(0, 30),
            x[s, who, 14] > 0,
        ]
        view = np.c_[
            line[n], wall[n], line[n] * aim(who, i), line[n] * aim(i, who), line[n] * (x[s, who, 14] <= 0) * aim(who, i)
        ]
        move = np.c_[
            motion(who), motion(i), motion(j), aim(who, i) - aim(who, i, prev), aim(i, who) - aim(i, who, prev)
        ]
        duel = np.c_[
            x[s, i, 5],
            x[s, j, 5],
            aim(i, j),
            aim(j, i),
            x[s, i, 14] > 0,
            x[s, j, 14] > 0,
            dist(i, j),
            x[s, i, 8].clip(0, 30),
        ]
        space = np.linalg.norm(x[s, :, :3] - x[s, who, None, :3], axis=2)
        ids = np.arange(10)
        other = (ids != who[:, None]) & (ids != i[:, None]) & (ids != j[:, None])
        same = ids // 5 == who[:, None] // 5

        def cues(name, count=count, h=h, space=space, s=s, who=who, i=i, j=j, other=other, same=same):
            a = count(name, h - 8, h)
            c = count(name, h - 16, h - 8)
            energy = np.exp(-space / (800 if name == "step" else 1600)) * other * (a[s] > 0)
            return np.c_[
                a[s, who],
                a[s, i],
                a[s, j],
                c[s, who],
                c[s, i],
                c[s, j],
                (energy * same).sum(1),
                (energy * ~same).sum(1),
            ]

        blocks.append(
            dict(pose=pose, view=view, move=move, duel=duel, shot=cues("shot"), step=cues("step"), damage=cues("take"))
        )
        rows.append((np.flatnonzero(active), y[active]))
    key = np.concatenate([v for v, _ in rows])
    tick = np.repeat(np.arange(len(hs)), [len(v) for v, _ in rows])
    y = np.concatenate([v for _, v in rows]).astype("f")
    banks = {name: np.stack([blk[name] for blk in blocks]).astype("f") for name in blocks[0]}
    # Rotate among other active hidden candidates of the same victim.
    _, first, group, size = np.unique(
        tick * len(z["r"]) + s[key], return_index=True, return_inverse=True, return_counts=True
    )
    peer = first[group] + (np.arange(len(key)) - first[group] + 1) % size[group]
    assert (s[key[peer]] == s[key]).all()

    def arm(mode):
        out = [baseline[key], hs[tick, None]]
        for name, v in banks.items():
            t = tick
            who = key
            if mode == "frozen":
                t = 0 * t
            if mode == "lag":
                t = (t - 1).clip(0)
            if mode == "coarse":
                t = t - t % 2
            if mode == "peer" and name != "duel":
                who = key[peer]
            a = v[t, who]
            if (
                mode == name
                or (mode == "mute" and name in ("shot", "step"))
                or (mode == "simple" and name not in ("pose", "view"))
            ):
                a = a * 0
            out.append(a)
        return np.column_stack(out).astype("f")

    meta = dict(
        s=s[key],
        u=who[key],
        opening=opening[key],
        h=hs[tick],
        hit=hit[key],
        death=victim[key],
        line=line[tick, key],
        multiple=size[group] > 1,
        y=y,
    )
    return b, r, u, meta, arm


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, a, arm = prepare(z)
    y = a["y"]
    print(len(y), y.sum(0), flush=True)
    out = dict(a)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in (
            "full",
            "frozen",
            "peer",
            "lag",
            "coarse",
            "view",
            "move",
            "pose",
            "shot",
            "step",
            "mute",
            "duel",
            "damage",
            "simple",
            "direct",
        ):
            if split != "strict" and mode not in ("full", "frozen", "peer", "lag", "view", "mute", "direct"):
                continue
            x = arm(mode)
            label = y if mode != "direct" else y[:, :1]
            p = np.mean([fit(x, label, tr[:, a["s"]], te[:, a["s"]], seed).sum(0) for seed in (531, 532, 533)], 0)
            out[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
