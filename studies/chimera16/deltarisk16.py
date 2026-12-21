"""At impact, forecast each living player's next kills, trades and survival.

Inlet injury clocks from deltagrid16. Today's role, resources, motion
and proximity form the baseline. Pose adds both sides' aim and current
static lines. Advance projects both positions from the last eight ticks,
reverse flips velocities. Rotate reassigns heading within each live side.
Action adds recent emitting and damage histories. Reaction tests changes
in pressure since a potential earlier cue and alignment with allies.
Shuffle cycles cue sources within team. All predictions are spectator
estimates, with no claim any signal was perceived.

Pool living players and fit regularized least squares to simultaneous
outcomes, clipping probabilities. Frags and trades count at least one.
Late means a death in 32..128 ticks, retaining earlier deaths as negatives.
No player IDs. Each risk set belongs to one whole-demo fold. All injury
rows for a round stay together. Average individual squared errors per
injury then by injury. Intervals resample held series at fixed scores.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from deltagrid16 import OPP, read
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from leanwarn16 import first
from reefhelp16 import flash
from volleyfirst16 import folds

SPLITS = ("strict", "teams", "maps", "extra")
LABELS = ("death", "frag", "trade", "late", "death5", "frag5", "early", "clean", "exchange")


def labels(z):
    def kill(time, trade=False):
        ok = (z["killer"] >= 0) & (z["died"] <= time)
        if trade:
            ok &= z["trade"]
        row, col = np.where(ok)
        got = np.zeros_like(ok)
        got[row, z["killer"][row, col]] = True
        return got

    dead = z["died"] <= 128
    frag = kill(128)
    y = np.stack(
        [
            dead,
            frag,
            kill(128, True),
            dead & (z["died"] >= 32),
            z["died"] <= 320,
            kill(320),
            z["died"] <= 32,
            frag & ~dead,
            frag & dead,
        ],
        axis=2,
    )
    assert not y[~z["live"]].any()
    return y


def design(z):
    live = z["live"]
    n = len(live)
    x = z["x"][:, -1]
    old = z["x"][:, 1]
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7] / 5000
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    blind = flash(z)
    slot = np.arange(10)[None]
    shooter = z["i"][:, None] == slot
    hurt = z["j"][:, None] == slot
    ally = live[:, :, None] & live[:, None, :] & ~OPP & ~np.eye(10, dtype=bool)
    opp = live[:, :, None] & live[:, None, :] & OPP
    loc = x[:, :, :3]
    dist = np.linalg.norm(loc[:, :, None] - loc[:, None], axis=-1)
    near = np.exp(-dist / 850)
    close = near * opp
    friends = near * ally
    v = loc - z["x"][:, -2, :, :3]
    speed = np.linalg.norm(v, axis=-1)
    travel = np.linalg.norm(loc - old[:, :, :3], axis=-1)
    peer = rotate(live)
    q = np.arange(n)[:, None]
    row = np.arange(n)

    def stack(*features):
        return np.stack(np.broadcast_arrays(*features), axis=2)[live].astype(float)

    def rev(f):
        return f.swapaxes(1, 2)

    index = np.arange(n)[:, None]
    slots = slot.ravel()
    count = ally.sum(2)
    enemies = opp.sum(2)
    origin = near[row, :, z["i"]]
    wounded = near[row, :, z["j"]]
    clock = (z["tick"] - z["start"]) / 64
    base = stack(
        shooter,
        hurt,
        z["ours"],
        slot < 5,
        hp,
        hp**2,
        gear,
        x[:, :, 6] / 100,
        (hp < 0.35),
        ready,
        x[:, :, 10],
        blind,
        x[:, :, 11],
        clock[:, None],
        count,
        enemies,
        friends.max(2),
        friends.sum(2),
        close.max(2),
        close.sum(2),
        origin,
        wounded,
        speed,
        travel,
        shooter * hp,
        hurt * hp,
        shooter * gear,
        hurt * gear,
        hurt * speed,
        (close * gear[:, None]).max(2),
        (close * (1 - hp[:, None])).max(2),
        (close * blind[:, None]).max(2),
        (close * ready[:, None]).max(2),
    )

    def aim(p):
        return np.exp(-degrees(p) / 18) * opp

    wall = z["wall"][:, 1] & ~z["screen"][:, 1] & ~blind[:, :, None]
    oldwall = z["wall"][:, 0] & ~z["screen"][:, 0]
    oldaim = aim(old)
    now = aim(x)
    tmp = x.copy()
    tmp[:, :, 3:5] = x[q, peer, 3:5]

    def block(angle, ray, project=False):
        focus = angle * (0.3 + 0.7 * ready[:, :, None])
        danger = focus * ray
        cols = []
        for vec in [ray, danger]:
            for u in [vec, rev(vec)]:
                cols.extend([u.max(2), u.sum(2)])
        for u in [danger, rev(danger)]:
            cols.extend(
                [
                    (u * close).max(2),
                    u.max(2) * hp,
                    u.max(2) * gear,
                    u.max(2) * speed,
                    (u * hp[:, None]).max(2),
                    (u * gear[:, None]).max(2),
                ]
            )
        if not project:
            for u in [angle, rev(angle)]:
                cols.extend([u.max(2), (u * close).max(2), u.sum(2)])
            cols.extend(
                [
                    (danger * rev(danger)).max(2),
                    rev(danger).max(2) * hurt,
                    danger.max(2) * shooter,
                    (rev(danger) * (1 - angle)).max(2),
                    (danger * (1 - rev(angle))).max(2),
                ]
            )
        return stack(*cols)

    def projected(angle, k):
        ray = z["line"][:, k : k + 2].mean(1)
        return block(angle, ray, True)

    shot = z["emit"][:, 1, :, 0]
    step = z["emit"][:, 1, :, 1]
    dmg = z["damage"][:, 1] / 100
    recent = stack(
        shot,
        step,
        dmg.sum(1),
        dmg.sum(2),
        shot > 0,
        step > 0,
        (close * shot[:, None]).max(2),
        (close * step[:, None]).max(2),
        (friends * shot[:, None]).max(2),
        (friends * step[:, None]).max(2),
        (rev(dmg) * now).max(2),
        (dmg * rev(now)).max(2),
        oldaim.max(2),
        rev(oldaim).max(2),
        oldwall.sum(2),
        oldwall.sum(1),
        speed * shot,
        speed * step,
    )

    def cues(wrong):
        # All historical signals here end at -32. Proximity measured
        # there, then track pressure over the subsequent half second.
        lag = z["emit"][:, 0]
        prior = z["damage"][:, 0].astype(float)
        uid = peer if wrong else np.broadcast_to(slots, live.shape)
        pre = old[:, :, :3]
        proximity = np.exp(-np.linalg.norm(pre[:, :, None] - pre[:, None], axis=-1) / 1000)
        sound = lag[index, uid]
        sources = [
            oldwall[index[:, :, None], slot[:, :, None], uid[:, None, :]]
            * oldaim[index[:, :, None], slot[:, :, None], uid[:, None, :]],
            proximity * (sound[:, None, :, 0] > 0),
            proximity * (sound[:, None, :, 1] > 0),
            rev(prior)[index[:, :, None], slot[:, :, None], uid[:, None, :]] > 0,
        ]
        cols = []
        for cue in sources:
            a = cue * opp
            cols.extend(
                [
                    a.max(2),
                    (a * now).max(2),
                    (a * (now - oldaim)).max(2),
                    (a * wall * rev(now)).max(2),
                    (a * (now - oldaim)).sum(2),
                ]
            )
        return stack(*cols)

    def support():
        focus = now * wall
        shared = focus[:, None] * ally[:, :, :, None]
        cover = shared.max(2)
        return stack(
            (cover * rev(focus)).max(2),
            (cover * focus).max(2),
            (rev(focus) * (1 - cover)).max(2),
            cover.max(2),
            (friends * shot[:, None]).sum(2),
            (friends * rev(focus).max(2)[:, None]).max(2),
        )

    swap = aim(tmp)
    blocks = dict(
        base=base,
        pose=block(now, wall),
        advance=projected(now, 0),
        reverse=projected(now, 2),
        rotate=block(swap, wall),
        turned=projected(swap, 0),
        dry=block(now, z["wall"][:, 1]),
        action=recent,
        reaction=cues(False),
        shuffle=cues(True),
        cover=support(),
    )
    paths = dict(
        base="base",
        pose="base pose",
        advance="base pose advance",
        reverse="base pose reverse",
        rotate="base rotate turned",
        dry="base dry",
        action="base pose advance action",
        reaction="base pose advance action cover reaction",
        shuffle="base pose advance action cover shuffle",
        cover="base pose advance action cover",
    )
    return blocks, paths


def moments(meta, r, live, blocks, paths, y):
    # Each sufficient-statistics block belongs to one demo. Check the
    # train/test masks again before combining blocks for every fit.
    demos = pd.factorize(meta.series.astype(str) + "/" + meta.demo)[0][r]
    x = np.column_stack([np.ones(live.sum()), *blocks.values(), y[live]])
    assert np.isfinite(x).all()
    m = y.shape[-1]
    ids = {}
    i = 1
    for k, v in blocks.items():
        ids[k] = np.arange(i, i + v.shape[1])
        i += v.shape[1]
    take = {k: np.concatenate([np.array([0])] + [ids[key] for key in path.split()]) for k, path in paths.items()}
    num, first, inverse = np.unique(demos, return_index=True, return_inverse=True)
    group = inverse[np.where(live)[0]]
    gram = []
    for k in range(len(num)):
        xx = x[group == k]
        gram.append(xx.T @ xx)
    gram = np.array(gram)

    def estimate(a, b):
        np.testing.assert_array_equal(a[first][inverse], a)
        np.testing.assert_array_equal(b[first][inverse], b)
        t = gram[a[first]].sum(0)
        var = np.diag(t) - t[0] ** 2 / t[0, 0]
        scale = var.clip(min=0.0025 * t[0, 0])
        scale[0] = 0
        design = x[b[np.where(live)[0]]]
        result = {}
        for name, idx in take.items():
            beta = np.linalg.solve(t[np.ix_(idx, idx)] + np.diag(0.008 * scale[idx]), t[idx, -m:])
            result[name] = (design[:, idx] @ beta).clip(0, 1)
        return result

    return estimate


def scores(d, s, r, live, y, pred, firstcase, z):
    rows = []
    slots = np.arange(10)
    away = live & (slots != z["i"][:, None]) & (slots != z["j"][:, None])
    loss = {k: (p - y) ** 2 for k, p in pred.items()}
    for scope, mask in [("all", live), ("away", away), ("first", live & firstcase[:, None])]:
        if s != "strict" and scope != "all":
            continue
        use = mask.any(1)
        frame = d.iloc[r[use]]
        w = np.full(len(frame), 1 / len(frame))

        def avg(x, mask=mask, use=use):
            return (x * mask[:, :, None]).sum(1)[use] / mask.sum(1)[use, None]

        for ref, key in [
            ("base", "pose"),
            ("pose", "advance"),
            ("reverse", "advance"),
            ("rotate", "advance"),
            ("dry", "pose"),
            ("advance", "action"),
            ("action", "cover"),
            ("cover", "reaction"),
            ("shuffle", "reaction"),
            ("base", "reaction"),
        ]:
            diff = avg(loss[ref] - loss[key])
            base = avg(loss[ref]).mean(0)
            for k, task in enumerate(LABELS):
                if k > 3 and ref not in ("base", "pose", "rotate", "advance"):
                    continue
                gain = diff[:, k].mean()
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        task=task,
                        ref=ref,
                        model=key,
                        n=len(frame),
                        base=base[k],
                        score=base[k] - gain,
                        gain=gain,
                        **compare(frame, diff[:, k], w),
                    )
                )
    return rows


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    z = read()
    live = z["live"]
    r = z["r"]
    y = labels(z)
    blocks, paths = design(z)
    est = moments(d, r, live, blocks, paths, y)
    rows = []
    for split in SPLITS:
        use, groups = folds(d, r, n, split)
        pred = {k: np.zeros(y.shape, np.float32) for k in paths}
        seen = np.zeros(len(y), int)
        for a, b in groups:
            assert not (a & b).any()
            seen[b] += 1
            for k, v in est(a, b).items():
                pred[k][b[:, None] & live] = v
        np.testing.assert_array_equal(seen, use)
        subset = {k: v[use] for k, v in pred.items()}
        sel = first(use, r, z["tick"])
        firstcase = np.isin(np.arange(len(y)), sel)
        rows.extend(
            scores(d, split, r[use], live[use], y[use], subset, firstcase[use], {k: z[k][use] for k in ("i", "j")})
        )
        np.savez(OUT / f"deltarisk-{split}-local.npz", r=r[use], tick=z["tick"][use], **subset)
        print(split, len(groups), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "deltarisk.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            (table.split == "strict") & (table.scope == "all") & table.task.isin(["death", "frag", "trade"]),
            ["ref", "model", "task", "base", "score", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
