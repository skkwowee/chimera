"""Predict the four surviving teammates' responses from increasingly
informative replay channels. Geometry of unseen enemies is excluded
from self/team controls. Sound source positions are spectator proxies."""

import numpy as np
from crocoiteeuclasechoice16 import events, wrap
from crocoitehambergitenet16 import FILE as NET
from crocoitehambergitenet16 import ROOT, degrees, development, fit, g, rotate, sample, torch
from crocoitelapislabel16 import FILE as LABEL
from crocoitelapisray16 import FILE as RAY

FILE = ROOT / "crocoitehambergitelocal-local.npz"
NAMES = ["turn", "acquire", "shared", "hit", "kill", "lost", "trade", "untraded", "hurt", "answer"]


def labels(a, z):
    q = a["q"]
    u = a["u"]
    v = a["killer"]
    i = a["s"][q]
    with np.load(RAY) as b, np.load(LABEL) as h:
        for f in (b, h):
            np.testing.assert_array_equal(a["s"], f["s"])
        ix = np.searchsorted(h["q"] * 100 + 10 * h["u"] + h["v"], q * 100 + 10 * u + v)
        np.testing.assert_array_equal(h["u"][ix], u)
        np.testing.assert_array_equal(h["v"][ix], v)
        seen = b["seen"]
        watch = seen[q, :, u, v]
        ally = (np.arange(10) // 5 == u[:, None] // 5) & (np.arange(10) != u[:, None])
        shared = (seen.transpose(0, 3, 1, 2)[q, v] & ally[:, None]).any(2)
        valid = (b["off"][None] <= z["remaining"][i, None]) & (b["off"] > 32)
        hit = h["hit"][ix]
        back = h["back"][ix]
        kill = h["kill"][ix]
        safe = (kill < 999) & (h["trade"][ix] == 0)
        harm = back < 999
        answer = harm & (hit > back) & (hit < 999)
        acquire = (watch & valid).any(1)
        team = (watch & valid & shared).any(1)
        opening = kill <= 128
        y = a["y"]
        binary = np.c_[acquire, team, hit < 999, kill < 999, y[:, 0, 5], opening, safe, harm, answer]
        return np.concatenate([y[:, :, 3:4], np.repeat(binary[:, None, :], 2, axis=1)], 2).astype("f")


def make_inputs(z, a):
    q, u = a["q"], a["u"]
    s = a["s"]
    k = a["killer"]
    i = s[q]
    eye = z["x"][i, 8, u]
    ids = np.arange(10)
    live = z["x"][s, 8, :, 5] > 0
    ally = (ids // 5 == u[:, None] // 5) & live[q] & (ids != u[:, None])
    enemy = (ids // 5 != u[:, None] // 5) & live[q]
    clock = (100 * z["r"][s, None].astype(np.int64) + ids) * 10**7 + z["t"][s, None]
    count = events(z)
    killer = ids == k[:, None]

    def polar(target):
        vec = target[:, :, :3] - eye[:, None, :3]
        angle = np.arctan2(vec[:, :, 1], vec[:, :, 0]) - np.deg2rad(eye[:, 3, None])
        return np.exp(-np.linalg.norm(vec, axis=2) / 1300), np.cos(angle), np.sin(angle)

    fixed = [eye[:, 4:8], eye[:, 8].clip(0, 30), eye[:, 9:12], eye[:, 14] > 0, u < 5]
    signed = []
    for j in (4, 6, 7):
        past = z["x"][i, j, u]
        delta = wrap(eye[:, 3] - past[:, 3])
        weight, front, side = polar(past[:, None])
        fixed.extend([abs(delta), weight, front])
        signed.extend([delta, side])
    for t in (0, 16, 32):
        fixed.extend([count(key, t - 16, t, clock)[q, u] > 0 for key in ("take", "shot", "step")])

    def block(f, h):
        x = np.column_stack(f)
        r = np.column_stack(h)
        return np.stack([np.c_[x, r], np.c_[x, -r]], 1).astype("f")

    own = block(fixed, signed)

    def encode(pos, mask):
        w, f, h = polar(pos)
        weight = w * mask
        return block([mask.sum(1), weight.max(1), (weight * f).sum(1)], [(weight * h).sum(1)])

    last = np.zeros_like(enemy, dtype=int)
    relay = last.copy()
    for j in range(1, 9):
        x = z["x"][s, j]
        see = z["view"][s, j - 1] & (degrees(x) <= 45) & (x[:, :, 14, None] <= 0) & (x[:, :, 5, None] > 0)
        last[see[q, u] & enemy] = j
        roster = ids // 5 == u[:, None] // 5
        relay[(see[q] & roster[:, :, None]).any(1) & enemy] = j

    def observed(index):
        pos = z["x"][i[:, None], index, ids]
        return np.concatenate([encode(pos, (index > 0) & mask) for mask in (enemy, killer)], 2)

    local = observed(last)
    team = observed(relay)
    full = observed(np.full_like(last, 8))
    mates = encode(z["x"][i, 8], ally)
    dead = encode(z["x"][i, 3], ids == a["dead"][:, None])
    wrong = rotate(live)

    def sound(mode):
        blocks = []
        for j in (4, 6, 8):
            t = z["off"][j]
            end = t - 16 if mode == "stale" else t
            for key in ("shot", "step"):
                active = count(key, end - 16, end, clock) > 0
                if mode == "wrong":
                    active = np.take_along_axis(active, wrong, 1)
                use = active[q] & enemy
                if mode == "no_opener":
                    use &= ~killer
                if mode in ("shot", "step") and mode != key:
                    use[:] = False
                blocks.append(encode(z["x"][i, j], use))
        return np.concatenate(blocks, 2)

    def design(mode):
        visible = team if mode in ("relay", "combined") else full if mode == "spectator" else local
        cues = sound(mode)
        if mode in ("self", "relay", "blind", "nodead", "spectator", "solo"):
            cues *= 0
        if mode == "blind":
            visible = local * 0
        return np.concatenate([own, mates * (mode != "solo"), dead * (mode != "nodead"), visible, cues], 2)

    return design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(NET) as b:
        valid = ~b["same"]
        a = {k: b[k][valid] for k in ("q", "u", "killer", "dead", "own", "told", "y")}
        a["s"] = b["s"]
        assert np.all(np.bincount(a["q"]) == 4)
    y = labels(a, z)
    a["y"] = y
    make = make_inputs(z, a)
    i = np.repeat(a["s"][a["q"]], 2)
    print(y[:, 0].sum(0), flush=True)
    inputs = {
        m: make(m).reshape(len(i), -1)
        for m in (
            "self",
            "nodead",
            "solo",
            "blind",
            "relay",
            "shot",
            "step",
            "sound",
            "stale",
            "wrong",
            "combined",
            "spectator",
            "no_opener",
        )
    }
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in inputs.items():
            a[split + "_" + mode] = fit(x, y.reshape(len(i), -1), tr[:, i], te[:, i], 733, True).sum(0).reshape(y.shape)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
