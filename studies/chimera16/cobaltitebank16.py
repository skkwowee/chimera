"""Cobaltite. Mark the first CT exchanging gun HP with the carrier group.

Freeze the carrier and every living T within 800 units of that player
at the preplant read, half a second after an opposing gun death.
Every CT is eligible, including the last killer. A unique directed
damage link must occur through five seconds and strictly before plant.
No carrier, tied links and no contact all yield no name. Keep all
preplant reads for friendly CT evaluations, regardless of T inventory.

Require a full second clear of personal gunfire and opposing gun HP
by both participants for a clean call. Conversion means the CT kills
that T before plant within the five seconds, even after taking the first
hit. A trade requires another T surviving their return tick to kill the
CT by gun within 96 ticks strictly after conversion. That return may
come after the plant or five-second endpoint. Survival and net are at
five seconds or earlier round end. Plant is within 15 seconds. Clocks
overlap. All future fields including movement are development labels.
"""

import numpy as np
from anatasebank16 import load, tracks
from cedarview16 import first
from cobaltiteroster16 import FILE as KIT
from grovegrid16 import routes
from history16 import development
from lazulitescore16 import OUT, setup

FILE = OUT / "cobaltitebank-labels-local.npz"
TASK = (
    "contest",
    "late",
    "clean",
    "defend",
    "carrier",
    "kill",
    "drop",
    "trade",
    "live",
    "ahead",
    "plant",
    "win",
    "move",
)
BINS = (31, 63, 320)


def build():
    z, b, u, fr, _ = setup()
    n = len(u)
    row = np.arange(n)
    r, t = z["r"][u], z["tick"][u]
    live = b["live"]
    order = z["order"][u]
    pos = z["pos"][u][row[:, None, None], np.arange(3)[None, :, None], order[:, None, :]]
    np.testing.assert_array_equal(live, pos[:, 2, :, 5] > 0)
    with np.load(KIT) as f:
        np.testing.assert_array_equal(f["u"], u)
        kit = f["kit"]
    carry = kit[:, 2, :5, 0]
    c = carry.argmax(1)
    has = carry.any(1)
    x = pos[:, 2, :, :3]
    distance = np.linalg.norm(x[:, :5] - x[row, c, None], axis=2)
    group = live[:, :5] & (distance < 800) & has[:, None]
    assert np.all(group >= carry)
    both = group[:, :, None] & live[:, None, 5:]
    link = np.stack([both, both.swapaxes(1, 2)], 1).reshape(n, 50)
    with np.load(OUT / "fuseclock-local.npz") as f:
        lookup = dict(zip(f["r"], f["tick"], strict=True))
        delay = np.array([lookup.get(a, 10**7) - j for a, j in zip(r, t, strict=True)])
        assert (delay > 0).all()
    plant = delay <= 960
    # Strict separation between prefix positions and future motion targets.
    e, _ = load()
    lut = {(a, j): k for k, (a, j) in enumerate(zip(e["r"], e["tick"], strict=True))}
    ids = [lut[a, j - 32] for a, j in zip(r, t, strict=True)]
    seq = tracks(e)[ids, 7:]
    np.testing.assert_array_equal(seq[:, 0], pos[:, 2])
    off = np.where((seq[..., 5] > 0).any(2), np.arange(13), 0).max(1)
    end = seq[row, off]
    dist = routes(development()[0], r, end[:, None])[:, 0]
    main = z["main"][u][row[:, None], order, 3]
    alt = z["alt"][u][row[:, None], order, 3]
    site = np.where(main[row, c] <= alt[row, c], z["site"][u], 1 - z["site"][u])
    start = np.where((site == z["site"][u])[:, None], main, alt)
    advance = (start - dist[row, :, site] >= 120) & (np.linalg.norm(x - end[..., :3], axis=2) >= 96)
    advance &= live & (b["d"] > 96) & has[:, None] & (end[..., 5] > 0)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
    personal = np.full((n, 10), 999)
    hit = np.full((n, 50), 999)
    killer = np.full((n, 10), 10)
    for q, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, s, v, gun, kind, hp = log[l:h].T
        dt = tick - t[q]
        work = (dt > 0) & (dt <= 416) & (gun == 1) & (s >= 0)
        opp = work & (v >= 0) & (s // 5 != v // 5)
        hurt = opp & (kind == 0) & (hp > 0) & (dt <= 320)
        shoot = work & (kind == 2) & (dt <= 320)
        use = hurt | shoot
        np.minimum.at(personal[q], s[use], dt[use])
        np.minimum.at(personal[q], v[hurt], dt[hurt])
        fire = hurt & (dt < delay[q])
        np.minimum.at(hit[q], 5 * s[fire] + v[fire] % 5, dt[fire])
        dead = opp & (kind == 1)
        killer[q, v[dead]] = s[dead]
    entry = np.where(link, hit, 999)
    lag = entry.min(1)
    tie = (lag <= 320) & ((entry == lag[:, None]).sum(1) > 1)
    event = (lag <= 320) & ~tie
    edge = entry.argmin(1)
    defender = edge >= 25
    ct = 5 + np.where(defender, (edge - 25) // 5, edge % 5)
    attack = np.where(defender, edge % 5, edge // 5)
    lead = np.minimum(personal[row, ct], personal[row, attack])
    dead = b["d"]
    when = dead[row, attack]
    fall = dead[row, ct]
    reply = killer[row, ct]
    kill = (killer[row, attack] == ct) & (when <= 320) & (when >= lag) & (when < delay)
    traded = (
        kill
        & (reply < 5)
        & (reply != attack)
        & (fall > when)
        & (fall <= when + 96)
        & (dead[row, reply.clip(max=9)] > fall)
    )
    target = event[:, None] & np.stack(
        [
            event,
            lag >= 64,
            lead >= 64,
            defender,
            attack == c,
            kill,
            kill & (attack == c),
            traded,
            fall > 320,
            b["gap"] < 0,
            plant,
            ~b["win_t"].astype(bool),
            advance[row, ct],
        ],
        1,
    )
    assert np.all((lead <= lag) | ~event)
    assert not (event & ~link[row, edge]).any()
    print("active, carried, supported, tie", n, has.sum(), (group.sum(1) > 1).sum(), tie.sum())
    print(TASK, target.sum(0))
    return dict(
        u=u,
        r=r,
        t=t,
        kit=kit,
        group=group,
        live=live,
        link=link,
        c=c,
        has=has,
        site=site,
        advance=advance,
        lag=lag,
        lead=lead,
        edge=edge,
        ct=ct,
        attack=attack,
        reply=reply,
        tie=tie,
        when=when,
        fall=fall,
        delay=delay,
        target=target,
        win=~b["win_t"].astype(bool),
        plant=plant,
        personal=personal,
    )


def read():
    with np.load(FILE) as f:
        return dict(f)


def masks(o):
    r = o["r"]

    def earliest(use):
        a = np.flatnonzero(use)
        ix = first(r[a], o["t"][a], -a)
        out = np.zeros(len(r), bool)
        out[a[ix]] = True
        return out

    all_ = np.ones(len(r), bool)
    return dict(
        all=all_,
        first=earliest(all_),
        carried=earliest(o["has"]),
        escort=earliest(o["group"].sum(1) > 1),
        choice=earliest((o["live"][:, 5:].sum(1) > 1) & o["has"]),
    )


if __name__ == "__main__":
    data = build()
    print({k: int(v.sum()) for k, v in masks(data).items()})
    np.savez_compressed(FILE, **data)
