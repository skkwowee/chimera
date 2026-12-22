"""Scheelite. Who gets to the closest threat first?

Use Petalite preplant reads, all ten live roles. Each player V has one
opponent A fixed by nearest 3-D distance at decision time. Race first
opposing gun HP on either V or A over five seconds. Allow all ten as
shooters. Same-tick draws and unresolved first shooters are a separate
audit flag scored with neither. A screen means a teammate H beats V to
damaging A before V is hit. This is an event proxy, no intent assumed.
Require V alive without opposing gun HP another 96 ticks for a safe
screen, through end of play if shorter. Development only.
"""

import numpy as np
from petalitescore16 import OUT, setup

FILE = OUT / "scheelitebank-labels-local.npz"
TASK = ("loss", "self", "screen", "safe", "late_safe", "break", "down", "trade", "untraded", "late_loss")


def select(z, b, u):
    n = len(u)
    row = np.arange(n)[:, None]
    xyz = z["pos"][u, 2][row, z["order"][u]][..., :3]
    dist = np.linalg.norm(xyz[:, :, None] - xyz[:, None], axis=-1)
    side = np.arange(10) // 5
    mask = (side[:, None] != side) & b["live"][:, None]
    a = np.where(mask, dist, np.inf).argmin(2)
    assert mask.any(2).all()
    return a


def build():
    z, b, u, _, _ = setup()
    n = len(u)
    row = np.arange(n)[:, None]
    me = np.arange(10)
    a = select(z, b, u)
    ok = b["live"]
    # Keep the follow-up window even on hits near five seconds.
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, s, d, gun, kind, hp = f["events"].astype("i8").T
    use = (kind == 0) & (gun == 1) & (hp > 0) & (s >= 0) & (d >= 0) & (s // 5 != d // 5)
    seq = np.sort((r[use] * 10 + d[use]) * 10**7 + t[use])
    clock = (z["r"][u, None].astype("i8") * 10 + me) * 10**7 + z["tick"][u, None]
    dt = np.r_[seq, 10**16][np.searchsorted(seq, clock + 1)] - clock
    full = np.where(dt <= 416, dt, 999)
    v = np.where(dt <= 320, dt, 999)
    np.testing.assert_array_equal(v[~b["tie"]], b["lag"][~b["tie"]])
    rival = v[row, a]
    tie = ok & ((b["tie"] & (v < rival)) | (b["tie"][row, a] & (rival < v)) | ((v == rival) & (v <= 320)))
    incoming = ok & (v < rival) & ~tie
    outgoing = ok & (rival < v) & ~tie
    src = np.where(incoming, b["shooter"], np.where(outgoing, b["shooter"][row, a], 10))
    lag = np.where(incoming | outgoing, np.minimum(v, rival), 999)
    direct = outgoing & (src == me)
    assist = outgoing & ~direct
    safe = assist & (b["death"] > lag + 96) & (full > lag + 96)
    convert = safe & (b["death"][row, a] <= lag + 96)
    late = lag >= 64
    fatal = incoming & b["y"][..., 6]
    trade = incoming & b["y"][..., 7]
    y = np.stack(
        [incoming, direct, assist, safe, safe & late, convert, fatal, trade, fatal & ~trade, incoming & late], -1
    )
    assert (src[assist] // 5 == np.broadcast_to(me // 5, src.shape)[assist]).all()
    assert not (assist & ~b["eligible"]).any()
    assert not ((src < 10) & ~ok[row, src.clip(max=9)]).any()
    assert (y[..., :3].sum(-1) == (src < 10)).all()
    print("ties", tie.sum(), "live", ok.sum(), "eligible", b["eligible"].sum())
    print(TASK, y.sum((0, 1)), (y * b["eligible"][..., None]).sum((0, 1)))
    return dict(
        u=u,
        eligible=b["eligible"],
        live=ok,
        lag=lag,
        src=src,
        rival=a,
        tie=tie,
        death=b["death"],
        v=full,
        y=y,
        win_t=b["win_t"],
        plant=b["plant"],
        duration=b["duration"],
    )


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
