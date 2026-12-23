"""Post-feed personal danger. Current roster, own state and gated
visual samples only in the personal model. No current hidden position,
identity, enemy inventory, allied sighting or sound enters this design."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoitefeedten16 import ROOT, degrees, development, events, fit, g, sample, torch
from crocoitepreaimphys16 import forward
from crocoiteripostecompare16 import get
from crocoiteriposteupdate16 import FILE as STEP

FILE = ROOT / "crocoiteirispersonal-risk-local.npz"
NAMES = ["death", "quick", "late", "kill", "incoming", "outgoing", "reply", "win"]


def base(z, d):
    with np.load(STEP) as f:
        b = get(f, 32)
    s = b["s"]
    x = z["x"][s, 8]
    live = x[:, :, 5] > 0
    q, w = np.where(live)
    u = s[q]
    own = x[q, w]
    count = events(z)
    clock = (100 * z["r"][u].astype(np.int64) + w) * 10**7 + z["t"][u]
    end = np.minimum(256, np.minimum(z["remaining"][u], z["plant"][u] - z["t"][u] - 1))

    def outcome(name):
        return count(name, 32, end, clock) > 0

    dead = outcome("dead")
    quick = count("dead", 32, np.minimum(end, 64), clock) > 0
    # First observed gun loss is the feed killer and candidate is the shooter.
    reply = (b["firstedge"][q] == w * 5 + z["p"][u] % 5) & (b["first"][q] == 1) & (b["lag"][q] <= 64)
    win = d.win.to_numpy()[z["r"][u]] == (w < 5)
    y = np.c_[dead, quick, dead & ~quick, outcome("kill"), outcome("take"), outcome("give"), reply, win].astype("f")
    # Actual loss time for hit lead; never enters an input.
    from crocoiteflashten16 import k

    log = np.r_[k.events()["dead"], 10**18]
    lag = log[np.searchsorted(log, clock + 32, "right")] - clock - 32
    np.testing.assert_array_equal(dead, lag <= end - 32)
    pulse = np.column_stack([count(k, h - 16, h, clock) for k in ("shot", "step", "give", "take") for h in (16, 32)])
    motion = []
    for j in (4, 6):
        earlier = z["x"][u, j, w]
        disp = own[:, :3] - earlier[:, :3]
        dot = (forward(earlier[:, 3:5]) * forward(own[:, 3:5])).sum(1)
        motion.extend([np.linalg.norm(disp, axis=1), dot, earlier[:, 5] - own[:, 5]])
    public = np.c_[
        w < 5,
        w == z["p"][u],
        w // 5 == z["p"][u] // 5,
        live[q, :5].sum(1),
        live[q, 5:].sum(1),
        (z["t"][u] + 32 - z["start"][u]) / 6400,
    ]
    self_ = np.c_[own[:, 5:8], own[:, 8].clip(0, 30), own[:, 9:12], own[:, 14] > 0, np.column_stack(motion), pulse]
    return dict(s=s, q=q, w=w, u=u, y=y, lag=np.where(dead, lag, 999), blind=own[:, 14] > 0), public, self_


def visual(z, a):
    s, q, w = [a[k] for k in ("s", "q", "w")]
    x = z["x"][s, 8]
    live = x[:, :, 5] > 0
    n = len(s)
    own = x[q, w]
    perm = rotate(live)
    gaze = forward(own[:, 3:5])

    def evidence(fov=45, stale=False):
        before = np.zeros((n, 10, 10), bool)
        age = np.full(before.shape, 99)
        loc = np.zeros((*age.shape, 3), "f")
        for j in range(4, 7 if stale else 9):
            pose = z["x"][s, j]
            ok = z["view"][s, j - 1] & (degrees(pose) <= fov) & (pose[:, :, 14, None] <= 0)
            loc = np.where(ok[:, :, :, None], pose[:, None, :, :3], loc)
            before |= ok
            age[ok] = int(32 - z["off"][j])
        return before, age, loc

    seen, age, loc = evidence()
    a.update(now=(age[q, w] == 0).any(1), seen=seen[q, w].any(1))

    def encode(data, donor):
        valid, delay, pt = data
        ok = valid[q, donor]
        t = delay[q, donor]
        diff = pt[q, donor] - own[:, None, :3]
        dist = np.linalg.norm(diff, axis=2).clip(1)
        align = (diff * gaze[:, None]).sum(2) / dist
        theta = np.degrees(np.arccos(align.clip(-1, 1)))
        threat = np.exp(-theta / 12)
        close = np.exp(-dist / 750)
        fresh = np.exp(-t / 24)
        values = []
        for v in (ok, t == 0, fresh, close, threat, np.exp(-theta / 3), fresh * threat, fresh * close):
            h = v * ok
            values.extend([h.sum(1), h.max(1)])
        return np.column_stack(values)

    lookup = dict(
        vision=encode((seen, age, loc), w),
        peer=encode((seen, age, loc), perm[q, w]),
        stale=encode(evidence(stale=True), w),
        narrow=encode(evidence(25), w),
    )
    angle = degrees(x)
    incoming = z["view"][s, 7].transpose(0, 2, 1)[q, w]
    their = np.exp(-angle.transpose(0, 2, 1)[q, w] / 12) * (x[q, :, 14] <= 0)
    gap = np.linalg.norm(x[q, :, :3] - own[:, None, :3], axis=2)
    enemy = live[q] & (np.arange(10) // 5 != w[:, None] // 5)
    full = []
    for v in (incoming, incoming * their, np.exp(-gap / 750) * enemy, their * enemy):
        full.extend([v.sum(1), v.max(1)])
    return lookup, np.column_stack(full)


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, public, self_ = base(z, d)
    lookup, hidden = visual(z, a)
    u = a["u"]
    print(len(u), a["y"].sum(0), a["now"].sum(), a["seen"].sum(), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("roster", "self", "vision", "stale", "peer", "narrow", "spectator"):
            if split != "strict" and mode == "roster":
                continue
            seen = lookup.get(mode, lookup["vision"])
            v = np.c_[
                public,
                self_ * (mode != "roster"),
                seen * (mode not in ("roster", "self")),
                hidden * (mode == "spectator"),
            ]
            a[split + "_" + mode] = fit(v.astype("f"), a["y"], tr[:, u], te[:, u], 735, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
