"""Iroko · spectator development snapshots before an injury is known.

Use the existing 24,968 Estuary preplant pauses, in their original order.
A row neither requires nor assumes an approaching fight. First death of
any cause through tick 192 or round end, ties by lower slot. The two time
bins split after tick 64. Unidentified or non-opposing authors can mark
a death but have no attributed kill or trade. A trade is a subsequent
opposing gun kill of that first killer by a different living member of
the victim's side, surviving the trade tick. Trade survival means still
alive at the end of the window. This window may exceed two seconds after
a very early death. A return need not be the second death.

Build the inputs before labels. Pair index is (victim slot, attacker
within opposing side). Include spectator geometry, approximate smoke
and flash, direct and projected lines, inventory, recent HP, fire and
steps. The anonymous audio flags interpolate the listener at emission
between previous poses. Drop bins with any in-range friendly source.
They capture possible cues only. No engine kill flags enter inputs.
"""

import numpy as np
from cedarview16 import events
from estuarygrid16 import read
from firstrike16 import I, J
from history16 import OUT, development
from teakbank16 import stack
from zephyrview16 import angle, gaze

BANK = OUT / "irokobank-local.npz"
V = np.repeat(np.arange(10), 5)
K = 5 * (1 - V // 5) + np.tile(np.arange(5), 10)
TASK = ("fire", "hit", "hurt", "die", "kill", "early_fire", "hurt_first", "trade")


def sounds(z, ev):
    n = len(z["row"])
    heard = np.zeros((n, 10, 2, 4), bool)
    ticks = np.array([-64, -32, -16, -8, 0])
    x = z["x"][:, [0, 1, 3, 4, 5], :, :3]
    when = np.full((n, 10), 999)
    hit = np.full((n, 10, 10), 999)
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    slots = np.arange(10)
    for b, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, clock, i, j, gun, kind, amount = ev[l:h].T
        lag = clock - z["tick"][b]
        fire = (kind == 2) & (gun == 1) & (i >= 0)
        use = (lag <= 0) & (lag > -64) & (fire | ((kind == 3) & (i >= 0)))
        if use.any():
            dt = lag[use]
            right = ticks.searchsorted(dt)
            left = right - 1
            w = ((dt - ticks[left]) / (ticks[right] - ticks[left]))[:, None, None]
            p = x[b, left] * (1 - w) + x[b, right] * w
            src = i[use]
            dist = np.linalg.norm(p - p[np.arange(len(src)), src, None], axis=-1)
            close = (src[:, None] != slots) & (dist <= np.where(fire[use, None], 2000, 1100))
            same = slots // 5 == src[:, None] // 5
            code = 8 * slots + 4 * fire[use, None] + 3 - (-dt[:, None] // 16)
            heard[b] = (
                (np.bincount(code[close], minlength=80) > 0) & (np.bincount(code[close & same], minlength=80) == 0)
            ).reshape(10, 2, 4)
        # Future targets only.
        future = (lag > 0) & (lag <= 192)
        dmg = future & (kind == 0) & (amount > 0) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        np.minimum.at(when[b], i[fire & future], lag[fire & future])
        np.minimum.at(hit[b], (i[dmg], j[dmg]), lag[dmg])
    return heard, when, hit


def inputs(z, d, heard):
    r = z["row"]
    n = len(r)
    live = z["live"]
    x = z["x"]
    now = x[:, -1]
    sec = (z["tick"] - z["start"]) / 64
    slots = np.arange(10)
    own = slots[:, None] // 5 == slots // 5
    friend = live[:, None, :] & own & ~np.eye(10, dtype=bool)
    dist = np.linalg.norm(now[:, None, :, :3] - now[:, :, None, :3], axis=-1)
    near = np.exp(-dist / 600)
    shift = np.diff(x[:, [3, 4, 5], :, :3], axis=1)
    aim = gaze(x[:, [3, 4, 5]].reshape(-1, 15)).reshape(n, 3, 10, 3)
    turns = angle(aim[:, :-1], aim[:, 1:])
    speed = np.linalg.norm(shift, axis=-1)
    ahead = (shift * aim[:, 1:]).sum(-1)

    def motion(k):
        return stack(speed[:, k] / 32, turns[:, k] / 45, ahead[:, k] / 32, np.abs(shift[:, k, :, 2]) / 24)

    kit = stack(
        now[:, :, 5] / 100,
        now[:, :, 6] / 100,
        now[:, :, 7] / 5000,
        now[:, :, 8].clip(0, 30) / 30,
        now[:, :, 9],
        now[:, :, 10],
        now[:, :, 11],
        now[:, :, 14] > 0,
        (near * friend).max(2),
        (near * friend).sum(2),
        (near * friend * (now[:, None, :, 5] / 100)).sum(2),
        np.broadcast_to(slots < 5, live.shape),
    )
    event = np.concatenate([z["emit"], z["damage"].sum(3)[..., None] / 100, z["damage"].sum(2)[..., None] / 100], 3)
    counts = live.reshape(n, 2, 5).sum(2)
    assert (counts > 0).all()
    total = (kit[:, :, :8] * live[..., None]).reshape(n, 2, 5, -1).sum(2)
    a, b = counts.T
    z0 = np.c_[
        sec / 90,
        sec > 60,
        sec > 85,
        a,
        b,
        a - b,
        a == 1,
        b == 1,
        total.reshape(n, -1),
        (a - b) / (a + b),
        (total[:, 0, 0] - total[:, 1, 0]) / (a + b),
        np.eye(25)[(a - 1) * 5 + b - 1],
    ]
    idx = K * 5 + V % 5
    np.testing.assert_array_equal(I[idx], K)
    np.testing.assert_array_equal(J[idx], V)

    def order(v):
        return v[:, idx].reshape(n, 10, 5, -1)

    with np.load(OUT / "islegrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["tick"], z["tick"])
        np.testing.assert_array_equal(f["valid"][:, idx], live[:, V] & live[:, K])
        state = order(f["base"])
        forward = order(f["front"])
        back = order(f["back"])
        old = order(f["cue"][:, :, :10])
        site = order(f["site"])
        weapon = order(f["weapon"])
    peer = np.where(live[:, None, :] & own, (slots - slots[:, None] - 1) % 5, 10).argmin(-1)
    return dict(
        r=r,
        g=z["r"],
        clock=z["tick"],
        live=live,
        peer=peer,
        kit=kit,
        move=motion(-1),
        earlier=motion(0),
        heard=heard,
        action=event.swapaxes(1, 2).reshape(n, 10, 8).astype("f"),
        roster=z0.astype("f"),
        state=state,
        forward=forward,
        back=back,
        old=old,
        site=site,
        weapon=weapon,
    )


def labels(z, d, fall, killer, gun, when, hit):
    r = z["r"]
    n = len(r)
    b = np.arange(n)
    dt = fall[r] - z["tick"][:, None]
    lag = np.where((dt > 0) & (dt <= 192), dt, 999)
    np.testing.assert_array_equal(lag, np.where(z["died"] <= 192, z["died"], 999))
    v = lag.argmin(1)
    delay = lag.min(1)
    active = delay < 999
    source = killer[r, v]
    ok = active & (source >= 0) & (source // 5 != v // 5) & z["live"][b, source]
    src = np.maximum(0, source)
    s = killer[r, src]
    trade = (
        ok
        & (s >= 0)
        & (s // 5 == v // 5)
        & (s != v)
        & (lag[b, src] > delay)
        & (lag[b, src] <= 192)
        & gun[r, src]
        & (dt[b, s] > lag[b, src])
    )
    assert z["live"][b[trade], s[trade]].all()
    saved = trade & (lag[b, s] == 999)
    start = np.where(active, 2 * v + (delay > 64), 20)
    end = np.where(active, 1 + 3 * (v // 5) + trade.astype(int) + (trade & ~saved), 0)
    author = np.where(ok, src % 5, -1)
    reply = np.where(trade, s % 5, 5)
    frag = np.zeros_like(lag, bool)
    k, j = np.where(lag < 999)
    i = killer[r[k], j]
    valid = (i >= 0) & (i // 5 != j // 5)
    frag[k[valid], i[valid]] = True
    gun_in = hit.min(1)
    targets = stack(
        when < 999,
        hit.min(2) < 999,
        gun_in < 999,
        lag < 999,
        frag,
        when <= 64,
        gun_in < when,
        trade[:, None] & (np.arange(10) == s[:, None]),
    )
    assert np.array_equal(np.isin(end, [2, 5]), saved)
    return dict(
        start=start,
        author=author,
        reply=reply,
        end=end,
        delay=delay,
        wait=np.where(trade, lag[b, src], 999),
        lag=lag,
        targets=targets,
        won=d.win.to_numpy()[z["row"]].astype(int),
        when=when,
        first_hit=hit.min((1, 2)),
    )


def main():
    d = development()[0]
    z = read()
    ev, fall, killer, gun = events(d, z)
    heard, when, hit = sounds(z, ev)
    t = inputs(z, d, heard)
    y = labels(z, d, fall, killer, gun, when, hit)
    for name, v in t.items():
        assert np.isfinite(v).all(), name
    np.savez(BANK, **t, **y)
    print(len(t["r"]), np.bincount(y["end"]), np.bincount(y["start"]), flush=True)


if __name__ == "__main__":
    main()
