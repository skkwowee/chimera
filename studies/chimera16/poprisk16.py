"""At +32 ticks, model which of the ten players dies by +320.

Include all causes, including a trade, and end the risk window at round
end. A round must still be preplant with all ten alive and unchanged HP
from detonation to the landmark. Check the first two seconds against
independent sampled health. Only poses through +32 enter the models.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from fuserisk16 import sets
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from recoverfield16 import rays
from recoverrace16 import binary


def deaths(r, tick):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    death = log[(log[:, 5] == 1) & (log[:, 3] >= 0)]
    lag = np.full((len(r), 10), 321, int)
    for key, ix in pd.Series(r).groupby(r).indices.items():
        a, b = np.searchsorted(death[:, 0], [key, key + 1])
        _, t, _, j, *_ = death[a:b].T
        assert len(j) == len(np.unique(j))
        dt = t[None, :] - tick[ix, None]
        lag[ix[:, None], j] = np.where((dt > 0) & (dt <= 320), dt, 321)
    return lag


def teams(z):
    return z.reshape(len(z), 2, 5).sum(2)


def peak(v):
    return v.reshape(-1, 2, 5).max(2)


def features(x, wall, smoke, angle, lag, other, clock, who, noise, prior):
    i = np.arange(len(x))
    old, now = x[:, 0], x[:, 1]
    side = np.arange(10) // 5
    same = side[:, None] == side
    enemies = ~same
    friends = same & ~np.eye(10, dtype=bool)
    peer = rotate(now[:, :, 5] > 0)
    hp, armor, cost = now[:, :, 5:8].transpose(2, 0, 1)

    def lift(v):
        return teams(v)[:, side]

    def layer(*args):
        return np.stack(np.broadcast_arrays(*args), axis=2).astype(float)

    def join(*args):
        return np.concatenate(args, axis=2)

    roster = layer(
        side,
        clock[:, None],
        side == who[:, None] // 5,
        np.arange(10) == who[:, None],
        hp,
        armor,
        cost,
        lift(hp),
        lift(cost),
        lift(cost)[:, ::-1],
    )

    def view(p, open_, theta, swap=False, stale=False):
        diff = p[:, None, :, :3] - p[:, :, None, :3]
        dist = np.linalg.norm(diff, axis=-1)
        close = np.exp(-dist / 700)
        ally = close * friends
        rival = close * enemies
        los = open_ & enemies
        area = layer(ally.max(2), ally.sum(2), rival.max(2), rival.sum(2), los.sum(2), los.sum(1))
        aim = np.exp(-theta / 18)
        dot = rival * aim
        visible = aim * los
        fire = (p[:, :, 8] > 0) & (p[:, :, 9] == 0)
        flash = p[:, :, 14].clip(0, 4) / 4
        # Risk of facing a ready enemy, with and without another ally
        # covering that same enemy's current position.
        share = (visible[:, None] * friends[None, :, :, None]).max(2)
        move = now[:, :, :3] - old[:, :, :3]
        if swap:
            move = move[i[:, None], peer]
        if stale:
            move = other
        toward = (diff * move[:, :, None]).sum(-1) / dist.clip(min=1)
        step = layer(np.linalg.norm(move, axis=2), (toward * rival).max(2), (toward * rival).max(1))
        gaze = layer(
            dot.max(2),
            dot.max(1),
            visible.max(2),
            visible.max(1),
            fire,
            flash,
            (visible * (1 - flash[:, :, None]) * fire[:, :, None]).max(1),
            (visible.transpose(0, 2, 1) * (1 - share)).max(2),
        )
        return area, step, gaze

    area, step, gaze = view(now, wall & ~smoke, angle)
    old_area, early, old_gaze = view(old, lag[0], lag[1], stale=True)
    place = join(roster, area)

    def combined(aim=angle, swap=False):
        _, speed, orient = view(now, wall & ~smoke, aim, swap=swap)
        return join(place, speed, orient)

    cloned = now.copy()
    cloned[:, :, 3:5] = old[:, :, 3:5]
    frozen = combined(degrees(cloned))
    cloned[:, :, 3:5] = now[i[:, None], peer, 3:5]
    current = join(place, step, gaze)
    forms = dict(
        roster=roster,
        place=place,
        before=join(roster, old_area, early, old_gaze),
        motion=join(place, step),
        current=current,
        frozen=frozen,
        peer=combined(degrees(cloned)),
        other=combined(swap=True),
        cues=join(current, noise),
        prior=join(current, prior),
        wrong=join(current, noise[i[:, None], peer]),
    )
    assert all(np.isfinite(v).all() for v in forms.values())
    return forms


def inputs(d):
    with np.load(OUT / "popgrid-local.npz") as z:
        r, tick, clock, who, x, present = [z[k] for k in ("r", "tick", "clock", "who", "x", "present")]
        np.testing.assert_array_equal(z["offsets"], [-64, -32, -16, -1, 0, 16, 32, 64, 128])
    with np.load(OUT / "popfire-targets-local.npz") as z:
        np.testing.assert_array_equal([r, tick], [z["r"], z["tick"]])
        delay, emit, prior, new = [z[k] for k in ("delay", "emit", "prior", "new")]
    with np.load(OUT / "popfield-local.npz") as z:
        np.testing.assert_array_equal([r, tick], [z["r"], z["tick"]])
        clear = z["wall"] & ~z["smoke"]
        theta = z["angle"]
    lag = deaths(r, tick)
    for col, t in [(6, 32), (7, 64), (8, 128)]:
        ok = present[:, col]
        np.testing.assert_array_equal((lag <= t)[ok], (x[:, col, :, 5] <= 0)[ok])
    keep = (x[:, 6, :, 5] == x[:, 4, :, 5]).all(1) & (delay > 32) & (x[:, 6, :, 13] == 0).all(1)
    s = np.flatnonzero(keep)
    assert (lag[s] > 32).all()
    past = x[s, 4, :, :3] - x[s, 1, :, :3]
    past[x[s, 1, :, 5] <= 0] = 0
    after = x[s, 6]
    wall, smoke = rays(d.iloc[r[s]].reset_index(drop=True), after, clock[s] + 0.5)
    live = degrees(after)
    enemy = who[:, None] // 5 != np.arange(10) // 5
    noise = emit[s] <= 32
    forms = features(
        x[s][:, [4, 6]], wall, smoke, live, (clear[s], theta[s]), past, clock[s], who[s], noise, prior[s, :, :2] > 0
    )
    data = dict(
        sel=s,
        r=r[s],
        tick=tick[s],
        x=after,
        clock=clock[s],
        who=who[s],
        wall=wall,
        smoke=smoke,
        angle=live,
        lag=lag[s],
        enemy=(new & enemy).any(1)[s],
        quiet=~noise[:, :, 0].any(1),
    )
    np.savez_compressed(OUT / "poprisk-local.npz", **data)
    return data, forms


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    data, forms = inputs(d)
    r = data["r"]
    y = data["lag"] <= 320
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        p = {k: np.full(y.shape, np.nan) for k in forms}
        for a, b in sets(d, n, r, split):
            for key, z in forms.items():
                p[key][b] = binary(z.reshape(len(r) * 10, -1), y.ravel(), a.repeat(10), b.repeat(10)).reshape(-1, 10)
        assert all(np.isfinite(v[use]).all() for v in p.values())
        np.savez_compressed(
            OUT / f"poprisk-{split}-local.npz", r=r[use], tick=data["tick"][use], **{k: v[use] for k, v in p.items()}
        )
        for scope, m in (
            ("all", use),
            ("first", use & np.r_[True, r[1:] != r[:-1]]),
            ("enemy", use & data["enemy"]),
            ("quiet", use & data["quiet"]),
        ):
            diff = setup(d, r[m])
            for task in ("death", "net"):

                def loss(z, m=m, task=task):
                    error = z[m] - y[m]
                    return (error**2).mean(1) if task == "death" else np.diff(teams(error), axis=1)[:, 0] ** 2

                scores = {k: loss(v) for k, v in p.items()}
                for key, l in scores.items():
                    ref = "cues" if key in ("wrong", "prior", "cues") else "current"
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            model=key,
                            ref=ref,
                            n=m.sum(),
                            deaths=y[m].sum(),
                            rate=y[m].mean(),
                            pred=p[key][m].mean(),
                            loss=l.mean(),
                            **diff(l - scores[ref]),
                        )
                    )
        print(split, flush=True)
    report = pd.DataFrame(rows)
    report.round(9).to_csv(OUT / "poprisk.csv", index=False)
    print(report.query("scope=='all' and task=='death' and split=='extra'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
