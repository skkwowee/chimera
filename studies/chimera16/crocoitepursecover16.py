"""Who is exposed to imminent loss? Separate incoming pressure from
same-target ally support and compare actual cue streams to controls."""

import numpy as np
from crocoitebearingnet16 import CACHE
from crocoitefeedten16 import degrees, events
from crocoitepurserisk16 import ROOT, build, development, fit, g, labels, rotate, sample, torch

FILE = ROOT / "crocoitepursecover-mutual-local.npz"


def support(z, s):
    x = z["x"][s, 4]
    live = x[:, :, 5] > 0
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(s, f["s"])
        near = np.exp(-f["route"] / 850)
    slot = np.arange(10)
    r = np.arange(len(s))[:, None]
    opp = live[:, :, None] & live[:, None, :] & (slot[:, None] // 5 != slot // 5)
    line = z["view"][s, 3]

    def facing(j):
        pose = x.copy()
        pose[:, :, 3:5] = z["x"][s, j, :, 3:5]
        return np.exp(-degrees(pose) / 12) * (x[:, :, 14, None] <= 0)

    look = facing(4)
    old = facing(1)
    count = events(z)
    key = (100 * z["r"][s, None].astype(np.int64) + slot) * 10**7 + z["t"][s, None]

    def stream(h):
        return np.stack([count(k, h - 16, h, key) for k in ("shot", "step", "give", "take")], 2)

    real = stream(0)
    stale = stream(-16)
    perm = rotate(live)

    def make(mode):
        focus = old if mode == "past" else look
        threat = (opp * focus * (line + 0.25 * near)).transpose(0, 2, 1)
        help = focus * opp * (line + 0.25 * near)
        ally = help.sum(1)[:, None, :] - help
        if mode == "swap":
            ally = ally[r, perm]
        fire = {"wrong": real[r, perm], "stale": stale}.get(mode, real)
        out = []
        for v in [threat, threat * ally, threat * help, near * opp * ally, near * opp * (look - old)]:
            out.extend([v.sum(2), v.max(2)])
        fields = np.stack(out, 2)
        cues = np.concatenate([v @ fire for v in (threat, near * opp, opp * (look - old) * near)], 2)
        return np.concatenate([fields * (mode != "zero"), cues * (mode not in ("zero", "support"))], 2)

    return make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = labels(z, 256)
    bank, make = build(z, a)
    q, w, s = bank["q"], bank["w"], bank["s"]
    x = make("full")
    extra = support(z, s)
    u = s[q]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("zero", "support", "full", "wrong", "stale", "past", "swap"):
            if split != "strict" and mode in ("past", "swap"):
                continue
            v = np.c_[x, extra(mode)[q, w]].astype("f")
            bank[split + "_" + mode] = fit(v, bank["y"], tr[:, u], te[:, u], 131, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
