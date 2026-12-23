"""Stolzite. Which defender has the tightest line on the carrier?
Match ally support and recent firing, damage and footstep emissions
to that defender. Drop emissions, delay them by half a second or
substitute a living teammate. Geometry estimates are spectator cues.
"""

import numpy as np
from wulfeniteclock16 import features
from wulfenitecover16 import extra, inventory
from wulfenitejoint16 import REF, ROOT, development, fit, g, load, prepare, tensor, time, torch

FILE = ROOT / "stolzitepair-line-local.npz"

from adamitenet16 import k as source
from mimetitefocus16 import m
from pyromorphitebomb16 import rotate
from stolzitenet16 import outcomes


def arms(z, w, inputs):
    guard = extra(z, w, inputs)("guard")
    state = features(z, w, inputs)("full")[:, -9:]
    base = torch.cat([guard, state], 1)
    c4 = inventory(z, w)[0]
    row = np.arange(len(c4))
    h = c4.argmax(1)
    x = inputs["stride"].cpu().numpy().reshape(-1, 5, 5, 58)
    line = x[row, h]
    risk = line[:, :, 41] * (1 - line[:, :, 19]) * (0.05 + line[:, :, 36] + line[:, :, 37]) + 0.1 * line[:, :, 38] * (
        line[:, :, 38] >= np.exp(-2)
    )
    j = risk.argmax(1)
    a = line[row, j]
    opp = j + 5
    # Exclude stale positive tails of the damage kernel beyond 32 ticks.
    valid = risk.max(1) > 0
    # Best angle of a living escort on the selected threat.
    mates = x[row, :, j]
    help_score = mates[:, :, 34] * (1 - mates[:, :, 5]) * (0.05 + mates[:, :, 29] + mates[:, :, 30]) * (~c4[:, :5])
    friend = help_score.argmax(1)
    support = mates[row, friend]
    seen = help_score.max(1) > 0
    focus = np.c_[a[:, [14, 15, 16, 18, 21, 22, 28, 29, 30, 31, 34, 36, 37, 38, 41]], risk.sum(1)] * valid[:, None]
    assist = np.c_[support[:, [0, 2, 4, 7, 8, 29, 30, 31, 36, 41]], help_score.sum(1)] * (valid & seen)[:, None]
    events = source.events()
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, tt, s, _, _, kind, _ = f["events"].T
    ok = (s >= 0) & (kind == 3)
    events["step"] = np.sort((100 * rr[ok].astype(np.int64) + s[ok]) * 10**7 + tt[ok])
    at = (100 * z["r"].astype(np.int64)[:, None] + np.arange(10)) * 10**7 + z["t"][:, None]

    def get(shift):
        out = []
        for key in ("shot", "give", "take", "step"):
            times = events[key]
            ix = np.searchsorted(times, at - shift) - 1
            out.append(np.exp(-(at - shift - times[ix.clip(min=0)]).clip(1, 999) / 16) * (ix >= 0))
        return np.stack(out, 2)

    now = get(0)
    late = get(32)
    alt = now[row[:, None], rotate(z["live"])]

    def make(name):
        q = {"wrong": alt, "delay": late}.get(name, now)
        cues = np.c_[q[row, h], q[row, opp] * valid[:, None], q[row, friend] * (valid & seen)[:, None]]
        if name in ("base", "aim", "ally"):
            cues *= 0
        if name == "quiet":
            cues[:, 3::4] = 0
        return torch.cat(
            [base, tensor(np.c_[focus * (name != "base"), assist * (name not in ("base", "aim")), cues].astype("f"))], 1
        )

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    w = load(z)
    keep, truth, dead = outcomes(z, w, d)
    make = arms(z, w, inputs)
    actual = tensor((6 * dead[:, :5].sum(1) + dead[:, 5:].sum(1))[keep])
    y = tensor(truth)
    print(len(truth), truth.mean(0))
    save = {k: z[k] for k in ("r", "t", "u")}
    with np.load(REF) as f:
        for k in save:
            np.testing.assert_array_equal(z[k], f[k])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = f[split + "_none"][keep]
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            mass = tensor(p)
            for name in ("base", "aim", "ally", "quiet", "full", "wrong", "delay"):
                if split != "strict" and name not in ("base", "ally", "full", "wrong", "delay"):
                    continue
                x = make(name)[tensor(keep)]
                mode = "joint"
                v = np.mean(
                    [fit(x, y, tr[:, keep], te[:, keep], seed, actual, mass, mode) for seed in (811, 812, 813)], 0
                )
                assert np.isfinite(v).all()
                save[split + "_" + name] = v
                print(
                    split,
                    name,
                    round(time.monotonic() - start, 2),
                    ((v[:, :3] - y.cpu().numpy()) ** 2).mean(0),
                    flush=True,
                )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
