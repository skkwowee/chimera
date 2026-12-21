"""Five-second site pressure, opening gunfights and 15-second outcomes.

At a development preplant pause, freeze the site nearest the current
carrier by radar route or use attacker concentration for a dropped C4.
At +5s a completed plant takes priority, then a CT or T no-plant end.
Otherwise count living players within 650 route units of this fixed site.
Five gunfight classes distinguish no unique opener and either opening
side with the shooter alive or dead at +5s. Both are concurrent targets.
Four missing continuing snapshots are masked from spatial supervision.
The demo features are spectator proxies. Cues do not imply awareness.
"""

import numpy as np
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from keelnet16 import DIED
from keelpay16 import sample
from passagegrid16 import read

FILE_OUT = OUT / "oakgrid-local.npz"
FIGHT = np.r_[0, 1 + np.repeat([0, 1, 0, 1], 7) + 2 * np.tile(DIED, 4)]


def inputs():
    d, h = development()[:2]
    p = read()
    r = p["r"]
    n = len(r)
    with np.load(OUT / "pressgrid-local.npz") as f:
        a = f["dist"][:, :, -1, :, 0]
        live = f["live"]
        c = f["carrier"]
    np.testing.assert_array_equal(live, h[:, -1, :, 5] > 0)
    now = live[r]
    focus = np.where(
        c[r].any(1),
        (c[r, None] * a[r]).sum(2).argmin(1),
        (np.exp(-a[r, :, :5] / 850) * now[:, None, :5]).sum(2).argmax(1),
    )
    order = np.c_[focus, 1 - focus]
    groups = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    after = np.minimum(r + 1, len(d) - 1)
    seconds = d.seconds.to_numpy()
    match = (groups[after] == groups[r]) & (seconds[after] - seconds[r] == 5)
    cont = p["y5"] == 0
    known = match | ~cont
    assert (~known).sum() == 4
    assert not (live[after] & ~now & match[:, None]).any()
    valid = cont & match
    close = live[after] & (a[after, focus] <= 650) & valid[:, None]
    carried = (c[after] & close).any(1)
    t, ct = close.reshape(n, 2, 5).sum(2).T
    state = np.select(
        [np.isin(p["y5"], [1, 2]), p["y5"] == 3, p["y5"] == 4, carried, t > 0], [4, 5, 6, 2 + (t > ct), 1], default=0
    )
    resume = p["y15"] - (p["y15"] >= 2)
    target = np.where(resume < 2, 2 * resume + p["win"], 2 + resume)
    assert ((target >= 2) | (p["left"] > 15)).all()
    assert ((state >= 4) | (p["left"] > 5)).all()
    assert ((state < 4) | (target == state - 1) | ((state == 4) & (target == 2))).all()
    assert np.array_equal(target % 2, p["win"])
    z, code, _ = sample(d)
    np.testing.assert_array_equal(z["r"], r)
    with np.load(OUT / "estuarygrid-local.npz") as f:
        np.testing.assert_array_equal(r, f["row"])
        dead = f["died"] <= 320
    with np.load(FILE) as f:
        cv = {s + "_" + k: f[s + "_" + k] for s in SPLITS for k in ("train", "test")}
        np.testing.assert_array_equal(c[r], f["carry"])
        opening = f["pos"][:, 0]
        frag = np.arange(10) == opening[:, None] // 5
        traded = frag & (f["reply"] == 2)[:, None]
        assert (dead[traded]).all()
    aux = np.stack([close, dead, frag, traded], 2)
    assert not (aux & ~now[:, :, None]).any()
    return (
        dict(
            r=r,
            group=groups[r],
            focus=focus,
            left=p["left"],
            live=now,
            carrier=c[r],
            known=known,
            site=state,
            fight=FIGHT[code],
            code=code,
            target=target,
            aux=aux,
            near=a[r, focus],
            **cv,
        ),
        d,
        h,
        order,
    )


def design(z, h, order):
    r = z["r"]
    n = len(r)
    live = z["live"]
    carry = z["carrier"]
    row = np.arange(n)
    peer = rotate(live)
    x = h[r]
    with np.load(OUT / "radargrid-local.npz") as f:
        np.testing.assert_array_equal(f["lags"], [128, 96, 64, 32, 0])
        dist = f["dist"][r][row[:, None], order, ..., 0]
    np.testing.assert_array_equal(dist[:, 0, -1], z["near"])
    near, far = dist[:, :, -1].transpose(1, 0, 2)
    with np.load(OUT / "breachfield-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        ctx = np.c_[f["state"], f["route"], z["left"] <= 5, z["left"] <= 10, z["left"] <= 15]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        pair = f["state"].reshape(n, 10, 5, -1)
        forward = f["forward"].reshape(n, 10, 5, -1)
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        a, b = np.where(live)
        np.testing.assert_array_equal(r[a], f["r"])
        np.testing.assert_array_equal(b, f["j"])
        pulse = np.zeros((n, 4, 10), "f")
        pulse[a, :, b] = f["bits"].sum(2)[:, ::-1]
    with np.load(OUT / "fireclock-local.npz") as f:
        fire = f["counts"][r]
    with np.load(OUT / "pastview-local.npz") as f:
        opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
        seen = (f["possible"][r, -4:] & opp).any(3)
        smoke = (f["smoke"][r, -4:] & opp).any(3)
        blind = f["flash"][r, -4:] > 0
    move = np.linalg.norm(np.diff(x[:, :, :, :3], axis=1), axis=-1).clip(max=155) / 125
    turn = abs((np.diff(x[:, :, :, 3], axis=1) + 180) % 360 - 180) / 90
    fall = -np.diff(x[:, :, :, 5], axis=1) / 100

    def pack(*args):
        return np.stack(np.broadcast_arrays(*args), 2).astype("f") * live[:, :, None]

    def cue(k):
        speed = move[:, k] - move[:, k - 1]
        start = pulse[:, k - 1]
        alert = seen[:, k - 1] | (start > 0) | (fall[:, k - 1] > 0)
        return pack(
            start,
            pulse[:, k],
            fire[:, k - 1],
            fire[:, k],
            fall[:, k - 1],
            fall[:, k],
            seen[:, k - 1],
            seen[:, k],
            smoke[:, k],
            blind[:, k],
            alert * speed,
            alert * turn[:, k],
            start * speed,
        )

    def motion(k):
        u, v = (dist[:, :, k - 1] - dist[:, :, k]).transpose(1, 0, 2) / 125
        a, b = (dist[:, :, k - 2] - dist[:, :, k - 1]).transpose(1, 0, 2) / 125
        return pack(
            u,
            v,
            a,
            b,
            move[:, k],
            move[:, k - 1],
            turn[:, k],
            turn[:, k - 1],
            (move[:, :-4] > 0.6).mean(1),
            np.exp(-near / 650) * u,
            u * carry,
        )

    def crowd():
        pos = x[:, -1, :, :3]
        gap = np.exp(-np.linalg.norm(pos[:, None] - pos[:, :, None], axis=3) / 650) * live[:, None]
        friend = gap * (~opp & ~np.eye(10, dtype=bool))
        return pack(
            friend.max(2),
            friend.sum(2),
            (gap * carry[:, None]).sum(2),
            (np.exp(-near / 650)[:, None] * friend).sum(2),
            (np.exp(-near / 650)[:, None] * gap * opp).sum(2),
        )

    base = pack(
        np.arange(10) < 5,
        carry,
        near / 1600,
        far / 1600,
        near <= 650,
        np.exp(-near / 600),
        np.exp(-far / 600),
        carry * np.exp(-near / 600),
        x[:, -1, :, 5] / 100,
        x[:, -1, :, 6] / 100,
        x[:, -1, :, 7] / 5000,
        *(pair[:, :, :, k].max(2) for k in (0, 2, 3, 4, 5, 6, 13, 16)),
        forward[:, :, :, 0].max(2),
    )
    signal = cue(-1)
    path = motion(-1)
    blocks = dict(
        base=base,
        crowd=crowd(),
        action=signal,
        other=signal[row[:, None], peer] * live[:, :, None],
        stale=cue(-3),
        move=path,
        wrong=path[row[:, None], peer] * live[:, :, None],
        back=motion(-3),
        context=ctx.astype("f"),
    )
    for k, v in blocks.items():
        assert np.isfinite(v).all(), k
    return blocks


if __name__ == "__main__":
    z, d, h, o = inputs()
    blocks = design(z, h, o)
    print(np.bincount(z["site"]), np.bincount(z["fight"]), np.bincount(z["target"]), z["aux"].sum((0, 1)))
    np.savez(FILE_OUT, **z, **blocks)
